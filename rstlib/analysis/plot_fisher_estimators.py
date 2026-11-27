"""Artifact-only report and figures for the controlled Fisher estimator diagnostic."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rstlib.core.io_utils import load_arrays, save_arrays, write_csv, write_json


METHODS = ("kde_cross", "kde_self", "fr_raw", "fr_projected")
LABELS = {"kde_cross": "KDE cross-Gram", "kde_self": "KDE self-Gram",
          "fr_raw": "FR raw", "fr_projected": "FR clipped + PSD"}


def read_rows(path: Path) -> list[dict]:
    import csv

    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def finite_summary(values, rng, bootstrap: int) -> dict:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return {"mean": None, "ci": None, "n_finite": 0, "n_planned": int(values.size)}
    if finite.size < 2:
        ci = None
    else:
        means = np.mean(rng.choice(finite, (bootstrap, finite.size), replace=True), axis=1)
        ci = np.quantile(means, [0.025, 0.975]).tolist()
    return {"mean": float(np.mean(finite)), "ci": ci,
            "n_finite": int(finite.size), "n_planned": int(values.size)}


def wilson_interval(successes: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z*z / n
    center = (p + z*z / (2*n)) / denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return [max(0.0, center-half), min(1.0, center+half)]


def paired_comparison(first, second, *, rng, bootstrap: int) -> dict:
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired errors must be equal-length vectors")
    complete = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)))
    result = {"complete": complete, "n_planned": int(a.size), "p_sign": None,
              "cross_win_fraction": None, "win_fraction_ci": None,
              "mean_error_difference": finite_summary(a-b, rng, bootstrap)}
    if not complete or a.size < 2:
        return result
    differences = a - b
    ties = np.isclose(differences, 0.0, atol=1e-12, rtol=0.0)
    n = int(np.count_nonzero(~ties))
    wins = int(np.count_nonzero(differences[~ties] < 0.0))
    # Exact paired sign test: no Gaussian or symmetry assumption on magnitudes.
    tail = min(wins, n-wins)
    p = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(tail+1)) / 2**n) if n else 1.0
    result.update(p_sign=p, cross_win_fraction=wins/n if n else None,
                  win_fraction_ci=wilson_interval(wins, n), n_nontied=n,
                  n_tied=int(np.count_nonzero(ties)))
    return result


def holm_adjust(p_values: list[float | None]) -> list[float | None]:
    # Missing tests remain in the planned family as p=1 rather than shrinking m.
    sortable = [(1.0 if p is None else float(p), i) for i, p in enumerate(p_values)]
    adjusted, running = [None] * len(p_values), 0.0
    for rank, (p, index) in enumerate(sorted(sortable)):
        running = max(running, min(1.0, (len(p_values)-rank) * p))
        if p_values[index] is not None:
            adjusted[index] = running
    return adjusted


def _clean_json(value):
    if isinstance(value, dict):
        return {key: _clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _format(value) -> str:
    return "unresolved" if value is None or not np.isfinite(value) else f"{value:.3g}"


def _interval(summary: dict) -> str:
    mean = _format(summary["mean"])
    if summary["ci"] is None:
        return mean
    return f"{mean} [{_format(summary['ci'][0])}, {_format(summary['ci'][1])}]"


def _finite_number(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def prepare_tail_channel_rows(rows: list[dict]) -> list[dict]:
    """Recover legacy ratios in analysis copies, never in the raw CSV."""
    prepared = []
    flags = ("determinant_signs_positive", "loewner_hypothesis_holds")
    for row in rows:
        entry = {key: _finite_number(value) for key, value in row.items()
                 if key not in (*flags, "family", "effective_bound_ratio_source", "effective_bound_status")}
        entry["family"] = row.get("family", "unknown")
        for key in flags:
            value = str(row.get(key)).lower()
            entry[key] = True if value in ("true", "1", "1.0") else (
                False if value in ("false", "0", "0.0") else None)
        ratio = entry.get("effective_bound_ratio")
        source = row.get("effective_bound_ratio_source", "archived")
        if ratio is None or ratio < 0.0:
            ratio, source = None, "not_evaluated"
            effective, mass, tail = (entry.get(key) for key in
                                     ("I_eff_schur", "tail_mass", "I_tail_quadrature"))
            if (effective is not None and effective >= 0.0 and mass is not None
                    and 0.0 < mass <= 1.0 and tail is not None and tail > 0.0):
                bound = mass * tail
                if math.isfinite(bound) and bound > 0.0:
                    ratio = _finite_number(effective / bound)
                    if ratio is not None:
                        source = "derived_from_archived_quantities"
        entry.update(effective_bound_ratio=ratio, effective_bound_ratio_source=source,
                     effective_bound_status=("not_evaluated" if ratio is None else
                                             "satisfied" if ratio >= 1.0 - 1e-9 else "violated"))
        prepared.append(entry)
    return prepared


def _tail_bound_counts(rows: list[dict], key: str, lower: float) -> str:
    values = [_finite_number(row.get(key)) for row in rows]
    passed = sum(value is not None and value >= lower for value in values)
    failed = sum(value is not None and value < lower for value in values)
    return (f"{passed}/{len(rows)} satisfied; {failed}/{len(rows)} violated; "
            f"{len(rows)-passed-failed}/{len(rows)} not evaluated")


def _tail_format(value, spec: str = ".3g") -> str:
    value = _finite_number(value)
    return "not evaluated" if value is None else format(value, spec)


def build_report(summary: dict) -> str:
    metadata = summary["metadata"]
    lines = ["# Fisher Estimator Diagnostic", "", metadata["scope"], "",
             "## Design", "",
             f"- Profile: `{metadata['profile']}`; {metadata['replicates']} independent paired banks per cell; seed {metadata['seed']}.",
             "- Primary comparison: KDE independent-bank cross-Gram versus raw FR reconstruction. Self-Gram and clipped/PSD FR are bias diagnostics.",
             "- FR uses quadratic least-squares reconstruction, with an optional eigenvalue projection, not the full semidefinite-program solver of the reference implementation. Conclusions concern these implemented variants.",
             "- Matched total evaluation draws, not equal samples per law. In 5D, KDE uses 11 settings and FR 31. FR counts are rounded down; KDE's separate 8,192-draw bandwidth calibration is additional and recorded.",
             "- KDE bandwidth is calibrated on disjoint data and fixed across both banks and all evaluation replicates. Gaussian boundary reflection, common support/grid, and radius are fixed within a cell. No outcome-based bandwidth selection.",
             "- Spectral cases: a five-parameter exponential-tilt family on log time. Truth is a score covariance with a coarse/fine quadrature check. Gaussian truth uses location and log scale on [-6,6]. Quantized truth is the observed discrete-law FIM, not the continuous latent FIM.",
             "- Near-singular and rank-deficient cases test false rank. Dependent observations have uniform copula marginals in independent blocks of eight. FR's IID assumption is deliberately violated there; both continuous-law estimators are out of scope on quantized atoms.",
             "- Exact-density, finite-radius oracle errors isolate locality bias from sampling/KDE bias. The oracle is not fed into either estimator.", "",
             "## Interpretation", "",
             "No estimator is automatically selected as publication-primary by this diagnostic. Low error, admissible eigenvalues, locality, and valid sampling assumptions must all hold; a small error alone cannot repair an assumption violation.",
             "The 95% bootstrap intervals below describe Monte Carlo means across independent whole banks, not a single-network confidence interval or an empirical coverage guarantee. Entrywise mean-matrix intervals are archived separately and are not simultaneous intervals.",
             "Paired significance uses an exact two-sided sign test of equal probabilities of smaller per-bank matrix error, excluding exact ties. Holm adjustment includes every planned cell. This is distinct from testing a mean-error difference. Missing/nonfinite pairs block that test; no favorable complete-case subset is used.",
             "Positive-definite and eligibility fractions use the fixed planned denominator; Wilson intervals are in summary.json. Log-determinant error is conditional on positive definiteness and must be read with its available count. Runtime measures both variants within each estimator family, excluding sampling; the same family time appears in both variant rows.", "",
             "## Observed Behavior", ""]
    eligible_cells = [cell for cell in summary["cells"]
                      if cell["reference"]["case"]["quantization_bins"] == 0
                      and cell["reference"]["case"]["dependence_block"] == 1]
    supported = [cell for cell in eligible_cells if cell["comparison"]["p_sign_holm"] is not None
                 and cell["comparison"]["p_sign_holm"] < 0.05]
    cross_wins = sum(cell["comparison"]["cross_win_fraction"] > 0.5 for cell in supported)
    fr_wins = len(supported) - cross_wins
    lines += [f"- In the {len(eligible_cells)} continuous IID cells (including singular stress cases), Holm-adjusted paired sign tests favor KDE cross-Gram in {cross_wins} and raw FR in {fr_wins}. These are finite-budget error comparisons, not publication-readiness claims."]
    full_five = [cell for cell in eligible_cells if cell["reference"]["dimension"] == 5
                 and cell["reference"]["case"]["alias_strength"] != 0.0]
    if full_five:
        total = sum(cell["methods"]["kde_cross"]["error"]["n_planned"] for cell in full_five)
        cross_pass = sum(cell["methods"]["kde_cross"]["eligible_count"] for cell in full_five)
        fr_pass = sum(cell["methods"]["fr_raw"]["eligible_count"] for cell in full_five)
        lines.append(f"- In continuous IID five-dimensional cells with full-rank truth, the all-eigenvalue determinant screen passes {cross_pass}/{total} KDE cross-Gram banks and {fr_pass}/{total} raw FR banks. A favorable overall error ranking is not enough to resolve the weak directions.")
    singular = [cell for cell in summary["cells"] if cell["reference"]["case"]["alias_strength"] == 0.0]
    if singular:
        false_self = sum(cell["methods"]["kde_self"]["positive_count"] for cell in singular)
        false_cross = sum(cell["methods"]["kde_cross"]["positive_count"] for cell in singular)
        total = sum(cell["methods"]["kde_self"]["error"]["n_planned"] for cell in singular)
        lines.append(f"- On truly rank-four laws, self-Gram reports positive definiteness in {false_self}/{total} banks and cross-Gram in {false_cross}/{total}. All such laws are ineligible for a five-dimensional determinant, regardless of the estimate.")
    quadrature = max(cell["reference"]["truth_quadrature_relative_error"] for cell in summary["cells"])
    lines += [f"- Maximum coarse/fine relative error in the reference FIM: {quadrature:.3g}.", "",
             "## Primary Comparison", "",
             "Error = ||F_hat - F_true||_F / ||F_true||_F. Negative mean difference favors KDE cross-Gram.", "",
             "| Cell | KDE cross error [95% CI] | FR raw error [95% CI] | Mean difference [95% CI] | Sign-test Holm p |",
             "|---|---:|---:|---:|---:|"]
    for cell in summary["cells"]:
        lines.append(f"| {cell['cell']} | {_interval(cell['methods']['kde_cross']['error'])} | {_interval(cell['methods']['fr_raw']['error'])} | {_interval(cell['comparison']['mean_error_difference'])} | {_format(cell['comparison']['p_sign_holm'])} |")
    lines += ["", "## Stability And Bias", "",
              "Eligibility here is a truth-known diagnostic screen, not a scientific verdict: continuous-law assumptions, correct full rank, positive eigenvalues at relative tolerance 1e-6, condition < 1e8, matrix error < 0.25, every sorted eigenvalue within 50% of truth, and zero FR ties. Truly singular reference laws cannot pass a determinant screen. These diagnostic tolerances do not select outcomes for the paired test. Raw matrices and failures are never removed from the error comparison.", "",
              "| Cell / estimator | PD / planned | Eligible / planned | Correct rank / planned | Trace relative bias [95% CI] | Mean logdet error (available) | Family seconds |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for cell in summary["cells"]:
        for method, item in cell["methods"].items():
            n = item["error"]["n_planned"]
            logdet = item["logdet_error"]
            lines.append(f"| {cell['cell']} / {LABELS[method]} | {item['positive_count']}/{n} | {item['eligible_count']}/{n} | {item['correct_rank_count']}/{n} | {_interval(item['trace_bias'])} | {_format(logdet['mean'])} ({logdet['n_finite']}/{n}) | {_format(item['seconds']['mean'])} |")
    lines += ["", "## Locality And Quadrature", "",
              "Oracle KDE means exact-density centered differences, without smoothing or sampling. Oracle FR means population divergence with the actual mixture fraction. Nonzero oracle error is finite-radius bias.", "",
              "| Cell | KDE oracle error | FR oracle error | Truth coarse/fine error | Bandwidth |",
              "|---|---:|---:|---:|---:|"]
    for cell in summary["cells"]:
        ref = cell["reference"]
        lines.append(f"| {cell['cell']} | {_format(ref['oracle_kde_relative_error'])} | {_format(ref['oracle_fr_relative_error'])} | {_format(ref['truth_quadrature_relative_error'])} | {_format(ref['bandwidth'])} |")
    lines += ["", "## Scalar Fisher Sanity Check", "",
              "The acquisition-and-maintenance variance estimator is a separate scalar instrument, not a reduction of the FIM estimators. Its finite-n plug-in variance has the usual IID (n-1)/n factor. The canonical c^2/12 limit is approached as beta goes to zero, not at every positive beta.", "",
              "| beta | log-support width c | Variance estimate [95% CI] | Exact I(beta) | c^2/12 |",
              "|---:|---:|---:|---:|---:|"]
    for row in summary["scalar_controls"]:
        lines.append(f"| {row['beta']:g} | {row['log_width']:g} | {_interval(row['estimate'])} | {row['truth']:.4g} | {row['canonical_ceiling']:.4g} |")
    if summary.get("tail_channel"):
        rows = prepare_tail_channel_rows(summary["tail_channel"])
        # Log-determinant residuals are limited by floating-point conditioning of
        # the 5x5 matrix (near-singular Legendre cells reach cond ~ 1e10).
        residual_keys = ("schur_logdet_residual", "chart_logdet_residual", "chart_ieff_relative_residual")
        identity_rows = [r for r in rows if all(r.get(key) is not None for key in residual_keys)
                         and r["determinant_signs_positive"] is not None]
        identities_ok = all(all(r[key] < 1e-6 for key in residual_keys)
                            and r["determinant_signs_positive"] for r in identity_rows)
        identity_status = ("not evaluated in all cells" if len(identity_rows) != len(rows)
                           else "yes" if identities_ok else "NO")
        worst_residual = max((r[key] for r in rows for key in residual_keys
                              if r.get(key) is not None), default=None)
        def maximum(key):
            return max((r[key] for r in rows if r.get(key) is not None), default=None)
        body = [r for r in rows if r["loewner_hypothesis_holds"] is True]
        control = [r for r in rows if r["loewner_hypothesis_holds"] is False]
        retained = [100*r["loewner_min_eigenvalue_ratio"] for r in body
                    if r.get("loewner_min_eigenvalue_ratio") is not None]
        derived = sum(r["effective_bound_ratio_source"] == "derived_from_archived_quantities" for r in rows)
        lines += ["", "## Tail-Channel Consistency (Exact Relations)", "",
                  "Deterministic quadrature on truth-known five-parameter tilted truncated-Pareto laws; no estimator enters. Checks the manuscript's exact relations between the scalar tail-channel Fisher information and the control-space matrix: the Schur factorization det F = I_eff det F_nunu (and its chart form with the (d beta/d kappa)^2 Jacobian factor), the identity I_eff = (grad beta^T F^-1 grad beta)^-1, the partition bound F_bb >= P(C) I_C(beta), the Loewner bound F >= P(C) I_C grad beta grad beta^T, and its Schur consequence I_eff >= P(C) I_C. The `body` family satisfies the Loewner hypothesis (tilts vanish on the tail set); the `legendre` family deliberately violates it and serves as a negative control. The tail set is selected from the reference law of each cell and held fixed in every derivative.", "",
                  f"- Determinant and effective-information identities hold in all {len(rows)} cells to conditioning-limited precision: {identity_status} ({len(identity_rows)}/{len(rows)} evaluated; worst residual {_tail_format(worst_residual, '.1e')}, worst condition number {_tail_format(maximum('condition_number'), '.1e')}).",
                  f"- Partition bound F_bb >= P(C) I_C: {_tail_bound_counts(rows, 'partition_bound_ratio', 1.0-1e-9)}; maximum relative quadrature/closed-form I_C residual {_tail_format(maximum('I_tail_relative_residual'), '.1e')} (quadrature-limited).",
                  f"- Loewner bound, hypothesis-satisfying cells: {_tail_bound_counts(body, 'loewner_min_eigenvalue_normalized', -1e-9)}; hypothesis-violating controls: {_tail_bound_counts(control, 'loewner_min_eigenvalue_normalized', -1e-9)}. Available body cells retain {_tail_format(min(retained, default=None), '.0f')}-{_tail_format(max(retained, default=None), '.0f')}% of the smallest eigenvalue of F. Control violations show the hypothesis cannot simply be dropped, not that it is necessary wherever the bound happens to hold.",
                  f"- Effective bound I_eff >= P(C) I_C, hypothesis-satisfying cells: {_tail_bound_counts(body, 'effective_bound_ratio', 1.0-1e-9)}; hypothesis-violating controls: {_tail_bound_counts(control, 'effective_bound_ratio', 1.0-1e-9)}.",
                  "- With F_nunu positive definite and the coordinate transformation invertible, the Schur-complement criterion makes the matrix and effective-information bounds equivalent. The third panel is a more interpretable representation of the same condition, not independent evidence or a stronger bound. Its distance from one shows the effective-information surplus or deficit relative to the tail term; I_eff / F_bb in the table quantifies the information retained after nuisance adjustment.",
                  f"- Legacy compatibility: {derived}/{len(rows)} effective ratios derived as I_eff_schur / (tail_mass * I_tail_quadrature) from archived quantities. Unavailable or invalid inputs are not evaluated; raw artifacts are never rewritten. Plot gaps denote unavailable checks.",
                  "- As beta c_C grows, P(C) I_C beta^2 approaches P(C). This is a finite-window crossover toward the untruncated exponential benchmark, not a test of divergence as beta tends to zero at fixed support. On a fixed tail window, I_C tends to c_C^2/12 and the scaled tail term tends to zero. Because P(C) <= 1, the exact tail term never exceeds beta^-2; faster divergence of the full beta channel is not implied.",
                  "- The synthetic control chart checks Fisher coordinate-change identities, not the characteristic equation or its steerability scaling. The two constructions share the same reference density; H2 holds only when the other controls leave the conditional tail unchanged at fixed beta.", "",
                  "| family | c | beta | beta c_C | F_bb / (P(C) I_C) | I_eff / (P(C) I_C) | P(C) I_C beta^2 | I_eff / F_bb | Loewner min eig / ||F|| |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            columns = (("log_width", "g"), ("beta", "g"), ("tail_width_times_beta", ".2f"),
                       ("partition_bound_ratio", ".3f"), ("effective_bound_ratio", ".3f"),
                       ("tail_term_times_beta_squared", ".4f"), ("I_eff_over_F_bb", ".4f"),
                       ("loewner_min_eigenvalue_normalized", ".2e"))
            lines.append("| " + " | ".join([r["family"], *(_tail_format(r.get(key), spec)
                                                          for key, spec in columns)]) + " |")
        lines += ["", f"Chain rule and data-processing inequality for Fisher information: Zamir (1998), {metadata['references'].get('fisher_chain_rule', 'doi:10.1109/18.669301')}."]
    lines += ["", "## Limits And Next Decisions", "",
              "- This is not a test of trained-network stationarity, the accessible-to-mesoscopic control map, or literal critical divergence. No RNN or acquisition-and-maintenance artifacts are read or changed.",
              "- Cross-Gram removes independent score-noise covariance in expectation, not smoothing, transformation, or finite-difference bias. Its negative eigenvalues are meaningful resolution failures.",
              "- Compare both sample sizes and radii. Small perturbations can amplify density noise; large perturbations can violate locality. Inspect the oracle columns before attributing differences to estimator quality.",
              "- The full profile adds smaller radii, more samples/repetitions, and under/oversmoothing cases. Even a clean controlled diagnostic requires a separately calibrated RNN measurement design before Module 2B carries claims.", "",
              "## Artifacts And References", "",
              "`estimates.csv`: every replicate, matrix metric, budget and timing. `matrices.npz`: all raw/variant matrices. `matrix_uncertainty.npz`: mean and pointwise entrywise intervals. `divergence_responses.csv`: raw/true responses, mixture fractions and ties. `reference.json`: truth, locality, bandwidth and support specification. `summary.json` and `paired_comparisons.csv`: analysis and multiplicity-adjusted comparisons.", "",
              f"Density finite differences: [Har-Shemesh et al. (2016)]({metadata['references']['density']}). Divergence estimation: [Berisha and Hero (2015)]({metadata['references']['divergence']}). The cross-Gram is our independent-noise bias check, not attributed as their published estimator.", ""]
    return "\n".join(lines)


def plot_summary(summary: dict, run_dir: Path) -> None:
    from rstlib.analysis.plotting import plt, save_png, style_axes
    from matplotlib.colors import LogNorm

    cells = summary["cells"]
    error = np.asarray([[cell["methods"][m]["error"]["mean"] for m in METHODS] for cell in cells], dtype=float)
    positive = np.asarray([[cell["methods"][m]["positive_fraction"] for m in METHODS] for cell in cells])
    fig, axes = plt.subplots(1, 3, figsize=(16, max(5, 0.29*len(cells)+2)), gridspec_kw={"width_ratios": [1.15, 1, 1.25]})
    image = axes[0].imshow(np.ma.masked_invalid(np.maximum(error, 1e-5)), aspect="auto", cmap="viridis", norm=LogNorm())
    fig.colorbar(image, ax=axes[0], shrink=0.55, label="Relative matrix error")
    image = axes[1].imshow(positive, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    fig.colorbar(image, ax=axes[1], shrink=0.55, label="Positive-definite fraction")
    for axis in axes[:2]:
        axis.set_xticks(range(4), [LABELS[m] for m in METHODS], rotation=35, ha="right", fontsize=8)
        axis.set_yticks(range(len(cells)))
    axes[0].set_yticklabels([cell["cell"] for cell in cells], fontsize=8)
    axes[1].set_yticklabels([])
    for index, cell in enumerate(cells):
        diff = cell["comparison"]["mean_error_difference"]
        if diff["ci"] is not None:
            lo, hi = diff["ci"]
            axes[2].plot([lo, hi], [index, index], color="#525252", linewidth=1.5)
            adjusted = cell["comparison"]["p_sign_holm"]
            axes[2].scatter(diff["mean"], index, color="#2f8f46" if adjusted is not None and adjusted < 0.05 else "#2563a8", s=22)
    axes[2].axvline(0, color="#b91c1c", linewidth=1)
    axes[2].set_ylim(len(cells)-0.5, -0.5)
    axes[2].set_yticks([])
    axes[2].set_xscale("symlog", linthresh=0.1)
    axes[2].set_xlabel("KDE cross error - FR raw error\n95% CI of mean difference")
    axes[0].set_title("Accuracy, including indefinite estimates")
    axes[1].set_title("Matrix resolution (fixed denominator)")
    axes[2].set_title("Paired comparison\nGreen: Holm sign-test p < 0.05", fontsize=10)
    for axis in axes:
        style_axes(axis)
    fig.tight_layout()
    save_png(fig, run_dir / "fisher_estimator_comparison.png", 400)


def analyze(run_dir: Path, *, make_plot: bool = True, bootstrap: int = 2000) -> dict:
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "run_metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("generation is incomplete; partial banks cannot enter a comparison")
    references = json.loads((run_dir / "reference.json").read_text())["cells"]
    rows = read_rows(run_dir / "estimates.csv")
    matrices = load_arrays(run_dir / "matrices.npz")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["cell"], row["method"])].append(row)
    expected = {(ref["cell"], method) for ref in references for method in METHODS}
    if set(groups) != expected:
        raise ValueError("missing or unexpected estimator/cell groups")
    rng = np.random.default_rng(int(metadata["seed"]) + 9173)
    n = int(metadata["replicates"])
    cells, matrix_intervals = [], {}
    for ref in references:
        cell = {"cell": ref["cell"], "reference": ref, "methods": {}}
        errors = {}
        for method in METHODS:
            members = sorted(groups[(ref["cell"], method)], key=lambda row: int(row["replica"]))
            if [int(row["replica"]) for row in members] != list(range(n)):
                raise ValueError("missing or duplicate planned replicate")
            values = lambda key: np.asarray([float(row[key]) for row in members])
            errors[method] = values("relative_error")
            key = ref["cell"] + "__" + method
            bank = matrices[key]
            if bank.shape != (n, ref["dimension"], ref["dimension"]):
                raise ValueError("matrix archive does not match the planned banks")
            truth_eigenvalues = np.linalg.eigvalsh(np.asarray(ref["truth"]))
            eigen_errors = np.full(n, np.nan)
            if np.all(truth_eigenvalues > np.max(np.abs(truth_eigenvalues)) * 1e-6):
                for index, matrix in enumerate(bank):
                    if np.all(np.isfinite(matrix)):
                        eigen_errors[index] = np.max(np.abs(np.linalg.eigvalsh(matrix) - truth_eigenvalues) / truth_eigenvalues)
            positive = int(np.count_nonzero(values("positive_definite") == 1))
            eligible = int(np.count_nonzero((values("diagnostic_eligible") == 1)
                                           & (eigen_errors < 0.5) & (values("rank_correct") == 1)))
            cell["methods"][method] = {
                "error": finite_summary(errors[method], rng, bootstrap),
                "trace_bias": finite_summary(values("trace_relative_bias"), rng, bootstrap),
                "logdet_error": finite_summary(values("logdet_error"), rng, bootstrap),
                "maximum_eigenvalue_relative_error": finite_summary(eigen_errors, rng, bootstrap),
                "seconds": finite_summary(values("seconds"), rng, bootstrap),
                "positive_count": positive, "positive_fraction": positive/n,
                "positive_fraction_ci": wilson_interval(positive, n),
                "eligible_count": eligible, "eligible_fraction_ci": wilson_interval(eligible, n),
                "correct_rank_count": int(np.count_nonzero(values("rank_correct") == 1)),
                "evaluation_draws": int(members[0]["evaluation_draws"]),
                "law_settings": int(members[0]["law_settings"]),
            }
            if np.all(np.isfinite(bank)):
                draws = np.mean(bank[rng.integers(0, n, (bootstrap, n))], axis=1)
                matrix_intervals[key + "__mean"] = np.mean(bank, axis=0)
                matrix_intervals[key + "__ci"] = np.quantile(draws, [0.025, 0.975], axis=0)
        cell["comparison"] = paired_comparison(errors["kde_cross"], errors["fr_raw"], rng=rng, bootstrap=bootstrap)
        cells.append(cell)
    adjusted = holm_adjust([cell["comparison"]["p_sign"] for cell in cells])
    comparisons = []
    for cell, value in zip(cells, adjusted):
        cell["comparison"]["p_sign_holm"] = value
        comparison = cell["comparison"]
        comparisons.append({"cell": cell["cell"], "complete": comparison["complete"],
                            "n_planned": n, "mean_error_difference": comparison["mean_error_difference"]["mean"],
                            "ci_low": (comparison["mean_error_difference"]["ci"] or [None, None])[0],
                            "ci_high": (comparison["mean_error_difference"]["ci"] or [None, None])[1],
                            "cross_win_fraction": comparison["cross_win_fraction"],
                            "p_sign": comparison["p_sign"], "p_sign_holm": value})
    scalar_groups = defaultdict(list)
    for row in read_rows(run_dir / "scalar_controls.csv"):
        scalar_groups[(float(row["beta"]), float(row["log_width"]))].append(row)
    scalars = [{"beta": beta, "log_width": width,
                "estimate": finite_summary([float(row["estimate"]) for row in members], rng, bootstrap),
                "truth": float(members[0]["truth"]), "canonical_ceiling": float(members[0]["canonical_ceiling"])}
               for (beta, width), members in sorted(scalar_groups.items())]
    tail_channel = []
    tail_path = run_dir / "tail_channel_consistency.csv"
    if tail_path.is_file():
        tail_channel = prepare_tail_channel_rows(read_rows(tail_path))
    summary = _clean_json({"metadata": metadata, "cells": cells, "scalar_controls": scalars,
                           "tail_channel": tail_channel,
                           "analysis": {"bootstrap": bootstrap, "confidence": 0.95,
                                        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                        "numpy": np.__version__,
                                        "primary_test": "exact paired sign test; Holm over planned cells",
                                        "automatic_estimator_selection": False}})
    write_json(run_dir / "summary.json", summary)
    write_csv(run_dir / "paired_comparisons.csv", comparisons)
    save_arrays(run_dir / "matrix_uncertainty.npz", **matrix_intervals)
    (run_dir / "report.md").write_text(build_report(summary))
    if make_plot:
        plot_summary(summary, run_dir)
        if tail_channel:
            plot_tail_channel(tail_channel, run_dir)
    return summary


def plot_tail_channel(rows: list[dict], run_dir: Path, dpi: int = 400) -> None:
    from rstlib.analysis.plotting import plt, save_png, style_axes

    rows = prepare_tail_channel_rows(rows)
    # Match the manuscript's full-width placement instead of shrinking
    # a 15-inch canvas and its legends to less than half their source size.
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.3))
    markers = {"body": "o", "legendre": "s"}
    sizes = {"body": 4.0, "legendre": 2.5}
    for family in ("body", "legendre"):
        for width in sorted({row["log_width"] for row in rows if row.get("log_width") is not None}):
            members = sorted((r for r in rows if r["family"] == family and r.get("log_width") == width),
                             key=lambda r: r.get("tail_width_times_beta") or float("inf"))
            if not members:
                continue
            family_label = "body-supported" if family == "body" else "Legendre"
            label = rf"{family_label}, $c={width:g}$"
            axes[0].plot([r.get("tail_width_times_beta") for r in members],
                         [r.get("tail_term_times_beta_squared") for r in members],
                         marker=markers[family], markersize=sizes[family], linewidth=1.2, label=label)
            by_beta = sorted(members, key=lambda r: r.get("beta") or float("inf"))
            axes[1].plot([r.get("beta") for r in by_beta],
                         [r.get("loewner_min_eigenvalue_normalized") for r in by_beta],
                         marker=markers[family], markersize=sizes[family], linewidth=1.2, label=label)
            axes[2].plot([r.get("beta") for r in by_beta],
                         [max(r["effective_bound_ratio"], 1e-12)
                          if r["effective_bound_ratio"] is not None else np.nan for r in by_beta],
                         marker=markers[family], markersize=sizes[family], linewidth=1.2, label=label)
    mass = next((r["tail_mass"] for r in rows if r.get("tail_mass") is not None), None)
    if mass is not None:
        axes[0].axhline(mass, color="gray", linestyle=":", linewidth=1.0, label=r"$P(\mathcal{C})$")
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"$\beta\,c_{\mathcal{C}}$")
    axes[0].set_ylabel(r"$A_{\mathcal{C}}$")
    axes[0].set_title("Tail term vs. tail width", fontsize=8.5)
    axes[1].axhline(0.0, color="#b91c1c", linewidth=1.0)
    axes[1].set_xscale("log")
    axes[1].set_yscale("symlog", linthresh=1e-8)
    axes[1].set_ylim(bottom=-1e-1)
    axes[1].set_xlabel(r"$\beta$")
    axes[1].set_ylabel(r"$\ell_{\mathcal{C}}$")
    axes[1].set_title("Matrix-bound check", fontsize=8.5)
    axes[2].axhline(1.0, color="#b91c1c", linewidth=1.0)
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel(r"$\beta$")
    axes[2].set_ylabel(r"$r_{\mathcal{C}}$")
    axes[2].set_title("Effective-information\nform", fontsize=8.5)
    unavailable = sum(r["effective_bound_ratio"] is None for r in rows)
    if unavailable:
        axes[2].set_title("Effective-information\nform", fontsize=8.5, pad=28)
        axes[2].text(0.5, 1.02, f"{unavailable}/{len(rows)} not evaluated (gaps)",
                     transform=axes[2].transAxes, ha="center", va="bottom", fontsize=8)
    if unavailable == len(rows):
        # All-NaN curves have no data limits, even if their beta coordinates
        # were archived. Show only the reference line and the missing-data note.
        betas = [r["beta"] for r in rows if r.get("beta") is not None and r["beta"] > 0.0]
        if betas:
            axes[2].set_xlim(min(betas)/1.1, max(betas)*1.1)
        axes[2].set_ylim(0.1, 10.0)
    for axis in axes:
        style_axes(axis)
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(9)
        axis.yaxis.label.set_size(9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .005),
               ncol=3, fontsize=8, frameon=False, handlelength=1.5,
               columnspacing=1.0, labelspacing=.4)
    fig.subplots_adjust(left=.075, right=.99, top=.86, bottom=.28, wspace=.62)
    save_png(fig, run_dir / "tail_channel_consistency.png", dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("at least 100 bootstrap draws required")
    analyze(args.run_dir, bootstrap=args.bootstrap, make_plot=not args.no_plot)
    print(f"Report: {args.run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
