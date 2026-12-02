"""All-neuron correction from immutable diagnostic observations."""

from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path

import numpy as np

from rstlib.core.decoupling_population import ALL_NEURONS, full_population_row
from rstlib.core.decoupling_inference import primary_time
from rstlib.core.io_utils import write_csv, write_json
from rstlib.analysis.plot_fisher_estimators import _clean_json
from rstlib.analysis.plot_rnn_decoupling import LEGACY_EFFECTIVE_COUNT, response_table, summarize
from rstlib.analysis.rnn_decoupling_review import (
    fit_free_review, render_paper_panels, summarize_review,
)


SCOPE = (
    "Post-run population correction: all neuron transport time scales, with the original "
    "fixed open tail interval, seeds, kicks, horizons and inference rules. Not a new "
    "preregistered replication. Original gradient-median-subset artifacts and verdict "
    "are unchanged. Effective learning rates remain Lambda times Gamma; bounded "
    "optimizer amplitudes preserve the asymptotic decay rate. Gate retention is a "
    "leading transport estimate, not a reconstruction of the full lag profile. "
    "Small gradients or small effective learning rates do not justify removing neurons."
)


def _legacy_tail_count(tau, lower, upper):
    """Replay the historical ratio of pooled to neuron-cluster dispersion."""
    inside = (tau > lower) & (tau < upper)
    if not inside.any() or tau.shape[1] < 2:
        return None
    log_tail = np.log(tau[inside] / lower)
    centered = np.zeros(tau.shape, dtype=float)
    centered[inside] = log_tail - log_tail.mean()
    cluster_ss = np.square(centered.sum(axis=0)).sum()
    if cluster_ss == 0:
        return None
    return float(log_tail.size * np.square(centered).sum() / cluster_ss)


def write_population_review(root, windows, cfg, original, paper_dir=None, *, legacy_effective_count=False):
    root = Path(root)
    output = root/"all_neurons"
    output.mkdir(exist_ok=True)
    corrected_cfg = {**cfg, "decoupling_population": ALL_NEURONS, "scope": SCOPE}
    corrected, hashes = [], {}
    for row in windows:
        path = (root/row["spectrum"]).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("external spectrum artifact")
        hashes[row["spectrum"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as arrays:
            observation = full_population_row(row, arrays, corrected_cfg)
            if legacy_effective_count:
                # The saved planning diagnostics refer to the gradient-selected
                # subset. Only the count is needed in the all-neuron bootstrap.
                for field in row:
                    if field.startswith("iid_reference_") or field.endswith("_independent_units") or field == "resolution_scope":
                        observation["gradient_subset_" + field] = observation.pop(field)
                observation[LEGACY_EFFECTIVE_COUNT] = _legacy_tail_count(
                    arrays["tau_all"], cfg["tau_min"], cfg["tau_max"])
                observation["resolution_scope"] = "Historical count assuming independent neuron trajectories, evaluated on all neurons."
            corrected.append(observation)
    responses = response_table(corrected, corrected_cfg, legacy_effective_count=legacy_effective_count)
    summary = summarize(responses, corrected_cfg)
    summary.update(scope=SCOPE, decoupling_population=ALL_NEURONS,
        original_population=cfg.get("decoupling_population", "gradient_median_subset"),
        original_primary_contrasts_supported=original.get("primary_contrasts_supported"),
        fisher_ceiling=math.log(cfg["tau_max"]/cfg["tau_min"])**2/12)
    # Retain the original subset-turnover flags as diagnostics, not membership
    # changes in the full population, whose identities are fixed throughout.
    review = summarize_review(windows, responses, corrected_cfg, summary)
    review["scope"] = SCOPE
    review["turnover_scope"] = "Gradient-median-mask turnover only; no neurons are removed from this analysis."
    review["fit_free"] = fit_free_review(root, corrected, corrected_cfg)
    summary["review"] = review
    time, amplitude = primary_time(cfg), min(cfg["amplitudes"])
    primary = lambda s: [x for x in s["cells"] if x["elapsed_updates"] == time and x["amplitude"] == amplitude]
    comparison = []
    for old, new in zip(primary(original), primary(summary)):
        selected = [r for r in corrected if int(r["control_index"]) == new["control_index"]
                    and int(r["elapsed_updates"]) == time and r["branch"] == "center"]
        cell = dict(control=new["control"], tail_mass_given_population=np.mean(
            [r["tail_mass_given_population"] for r in selected]) if selected else None)
        for field in ("beta_hat", "tau_q95", "empirical_tilt_information", "fitted_fisher_information",
                      "variance_ratio", "family_ks", "signed_gain"):
            cell["original_"+field] = old["metrics"][field]["mean"]
            cell["all_neurons_"+field] = new["metrics"][field]["mean"]
        comparison.append(cell)
    summary["population_comparison"] = comparison
    figures = render_paper_panels(review, corrected_cfg, summary, output, paper_dir)
    repo = Path(__file__).resolve().parents[2]
    sources = ("rstlib/analysis/rnn_population_review.py", "rstlib/core/decoupling_population.py",
        "rstlib/analysis/rnn_decoupling_review.py", "rstlib/analysis/plot_rnn_decoupling.py",
        "rstlib/analysis/plot_fisher_estimators.py", "rstlib/core/rnn_command.py",
        "rstlib/core/measurement.py", "rstlib/core/strategy_comparison.py",
        "rstlib/core/decoupling_inference.py", "rstlib/analysis/plotting.py", "rstlib/core/io_utils.py")
    inputs = ("resolved_config.json", "windows.csv", "responses.csv", "summary.json",
              "run_metadata.json", "failures.json", "planning.json", "report.md")
    summary["provenance"] = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        input_sha256={p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in inputs if (root/p).is_file()},
        spectrum_sha256=hashes,
        source_sha256={p: hashlib.sha256((repo/p).read_bytes()).hexdigest() for p in sources},
        figure_sha256={p: hashlib.sha256((output/p).read_bytes()).hexdigest() for p in figures}, png_dpi=400)
    write_csv(output/"windows.csv", _clean_json(corrected))
    write_csv(output/"responses.csv", _clean_json(responses))
    write_csv(output/"population_comparison.csv", _clean_json(comparison))
    write_csv(output/"law_motion.csv", _clean_json(review["fit_free"]["rows"]))
    write_json(output/"analysis_config.json", corrected_cfg)
    write_json(output/"summary.json", _clean_json(summary))
    lines = ["# All-Neuron Decoupling Analysis", "", SCOPE, "",
        f"Original registered verdict: {original.get('primary_contrasts_supported')} (unchanged).",
        f"Same-rule all-neuron result (post-run): {summary.get('primary_contrasts_supported')}.", "",
        "Uncertainty resamples complete seeds, not neurons or snapshots. All planned cases remain. "
        "The three original contrast tests retain their Holm family; fit-free tests retain a separate two-test family.", "",
        "| Control | Mean beta | q95 | Log-time variance | Model Fisher | Variance / Fisher | KS | Median gain | Tail mass |",
        "|---|---|---|---|---|---|---|---|---|"]
    for c, med, comp in zip(primary(summary), review["cells"], comparison):
        vals = [c["metrics"][k]["mean"] for k in ("beta_hat", "tau_q95", "empirical_tilt_information",
            "fitted_fisher_information", "variance_ratio", "family_ks")]
        vals += [med["signed_gain"]["median"], comp["tail_mass_given_population"]]
        lines.append(f"| {c['control']:g} | " + " | ".join("unresolved" if x is None else f"{x:.6g}" for x in vals)+" |")
    for c in summary["contrasts"]:
        lines += ["", f"{c['name']}: {c['positive_pairs']}/{c['n_planned']} positive; "
                  f"adverse Holm p={c.get('p_worst_holm', c['p_holm'])}; mean difference {c['mean_difference']}."]
    lines += ["", "## Fit-Free Checks", ""]
    for c in review["fit_free"]["contrasts"]:
        lines.append(f"{c['name']}: ratio={c['ratio_of_medians']}, CI={c['ratio_ci']}, "
                     f"adverse Holm p={c['p_worst_holm']}; {c['missing_sensitivity']}.")
    lines += ["", "## Scope", "", review["turnover_scope"],
        "The variance is empirical log-time spread. It estimates beta-Fisher only under the stated exponential family; "
        "model curvature and empirical variance are not interchangeable when adequacy fails. "
        "The model ceiling c^2/12 is not a bound on arbitrary empirical variances. "
        "Small AdamW second moments do not imply zero effective learning rate. "
        "No training, support selection, seed replacement or changed Experiment 2 estimator was performed.", "",
        "Per-seed values, all horizons, comparison with the archived subset, intervals and hashes are in the adjacent CSV/JSON files."]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    return summary
