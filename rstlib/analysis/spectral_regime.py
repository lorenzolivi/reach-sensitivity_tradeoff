"""Offline empirical CCDFs and an illustrative light-tailed spectral reference.

No training, measured coupling envelopes, or iid-neuron inference. Fixed-window
model diagnostics remain in the audit tables, separate from the simple figure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from rstlib.core.rnn_command import fitted_law


FIT_RANGE = (100., 10000.)
SENSITIVITY_RANGES = ((10., 100.), (100., 1000.), (1000., 10000.), (10000., 100000.))
TAIL_CUTOFFS = (10., 30., 100., 300., 1000.)
LAGS = np.logspace(0, 6, 301)


def ccdf(values, grid):
    """Strict empirical survival, retaining every finite positive observation."""
    values = np.sort(np.asarray(values, dtype=float).ravel())
    if not values.size or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("CCDF requires a complete finite positive spectrum")
    return 1. - np.searchsorted(values, grid, side="right") / values.size


def pareto_survival(grid, beta, lower, upper):
    y = np.clip(np.log(np.asarray(grid) / lower), 0., np.log(upper/lower))
    width = np.log(upper/lower)
    if abs(beta*width) < 1e-7:
        return 1. - y/width
    return np.exp(-beta*y) * (-np.expm1(-beta*(width-y))) / (-np.expm1(-beta*width))


def light_tailed_reference(grid, median):
    """Analytic exponential CCDF matched in median, not a trained control."""
    grid = np.asarray(grid, dtype=float)
    if not np.isfinite(median) or median <= 0 or not np.isfinite(grid).all() or np.any(grid < 0):
        raise ValueError("reference needs a positive finite median and nonnegative finite grid")
    return np.exp(-np.log(2.)*grid/median)


def retention_envelope(tau, lags=LAGS):
    """Equal snapshot/neuron mixture; no tail conditioning or fitted beta."""
    tau = np.asarray(tau, dtype=float)
    if tau.ndim != 2 or not tau.size or not np.isfinite(tau).all() or np.any(tau <= 0):
        raise ValueError("envelope requires complete snapshot-by-neuron time scales")
    # Bounded memory even for larger archives. No extrapolated spectral tail.
    return np.array([np.exp(-lag/tau).mean() for lag in lags])


def log_fit(lags, envelope, interval=FIT_RANGE):
    mask = (lags >= interval[0]) & (lags <= interval[1])
    selected = np.asarray(envelope)[mask]
    if selected.size < 3 or not np.isfinite(selected).all() or np.any(selected <= 0):
        return dict(slope=None, exponent=None, intercept=None, r_squared=None,
                    max_abs_log10_residual=None, n_grid_points=int(selected.size))
    x, y = np.log10(lags[mask]), np.log10(selected)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (intercept+slope*x)
    total = np.sum((y-y.mean())**2)
    return dict(slope=float(slope), exponent=float(-slope), intercept=float(intercept),
                r_squared=float(1-np.sum(residual**2)/total) if total > 1e-24 else None,
                max_abs_log10_residual=float(np.max(np.abs(residual))),
                n_grid_points=int(selected.size))


def geometric_envelope(matrix):
    """Do not turn underflowed zero envelopes into an artificial fitted tail."""
    with np.errstate(divide="ignore"):
        return np.exp(np.mean(np.log(matrix), axis=0))


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_clean(rows))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_records(root, experiment, cfg):
    """One planned record per control/seed, with explicit missing sources."""
    if experiment == "exp0":
        source = root/"windows.csv"
        time = cfg["primary_response_time"]
        rows = [r for r in _read(source) if r["branch"] == "center"
                and int(r["elapsed_updates"]) == time]
        planned = cfg["replicas"]
    else:
        source = root/"validation_origins.csv"
        rows = _read(source)
        planned = cfg["response_evaluation_seeds"]
    index = {}
    for row in rows:
        key = int(row["control_index"]), int(row["replica"])
        if key in index:
            raise ValueError(f"duplicate planned case: {key}")
        index[key] = row
    records = []
    for control_index, control in enumerate(cfg["control_values"]):
        for replica in range(planned):
            row = index.get((control_index, replica), {})
            if experiment == "exp0":
                seed = int(row.get("seed", cfg["seed"]+replica*cfg["replica_seed_stride"]))
                rel = row.get("spectrum", f"spectra/c{control_index}_r{replica}_center_t{time}.npz")
            else:
                seed = int(row["seed"]) if row.get("seed") else None
                rel = f"measurements/validation_c{control_index}_s{seed}_late.npz" if seed else None
            path = (root/rel).resolve() if rel else None
            if path is not None and root.resolve() not in path.parents:
                raise ValueError("spectrum outside source archive")
            records.append(dict(control_index=control_index, control=control, replica=replica,
                                seed=seed, source=rel, path=path,
                                optimizer_step=int(row["step"]) if row.get("step") else None))
    if set(index)-{(r["control_index"], r["replica"]) for r in records}:
        raise ValueError("unexpected archived control/replica")
    return records, source


def _stats(values, rng):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not values.size:
        return dict(n=0, mean=None, median=None, p10=None, p90=None, mean_ci95=None)
    ci = None
    if len(values) > 1:
        ci = np.quantile(rng.choice(values, (4000, len(values)), replace=True).mean(axis=1), [.025, .975])
    return _clean(dict(n=len(values), mean=values.mean(), median=np.median(values),
                      p10=np.quantile(values, .1), p90=np.quantile(values, .9), mean_ci95=ci))


def analyze(root, experiment, dpi=600, paper_dir=None):
    root = Path(root).resolve()
    if dpi < 400:
        raise ValueError("publication figures require at least 400 dpi")
    cfg_path = root/"resolved_config.json"
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("dataset", "synthetic") != "synthetic":
        raise ValueError("spectral-regime analysis requires a synthetic archive")
    records, table_path = archive_records(root, experiment, cfg)
    lower, upper = cfg["tau_min"], cfg["tau_max"]
    tail_grid = np.geomspace(lower, upper, 241)
    full_grid = np.geomspace(.1, 1e7, 401)
    rows, cutoffs = [], []
    curves = {k: [] for k in ("full_ccdf", "conditional_ccdf", "model_ccdf")}
    hashes = {str(p.relative_to(root)): _sha(p) for p in (cfg_path, table_path)}
    for record in records:
        item = {k: v for k, v in record.items() if k != "path"}
        item.update(raw_status="missing", model_resolved=False, plot_included=False)
        current = {"full_ccdf": np.full_like(full_grid, np.nan),
                   "conditional_ccdf": np.full_like(tail_grid, np.nan),
                   "model_ccdf": np.full_like(tail_grid, np.nan)}
        path = record["path"]
        if path is not None and path.is_file():
            hashes[item["source"]] = _sha(path)
            with np.load(path, allow_pickle=False) as data:
                tau = np.array(data["tau_all"], dtype=float)
            valid = tau.ndim == 2 and tau.size and np.isfinite(tau).all() and (tau > 0).all()
            item["raw_status"] = "finite_positive" if valid else "invalid_raw_spectrum"
            if valid:
                inside = (tau > lower) & (tau < upper)
                fit = fitted_law(tau[inside], cfg)
                resolved = bool(fit["numerical_resolved"])
                item.update(model_resolved=resolved, plot_included=resolved, n_snapshots=tau.shape[0], n_neurons=tau.shape[1],
                            fraction_below_or_at_lower=float(np.mean(tau <= lower)),
                            fraction_above_or_at_upper=float(np.mean(tau >= upper)),
                            tail_mass=float(inside.mean()), beta=fit["beta_hat"],
                            family_ks=fit["family_ks"], variance_ratio=fit["variance_ratio"],
                            family_adequate=fit["family_adequate"],
                            model_failure=fit.get("numerical_failure", ""),
                            q10=float(np.quantile(tau, .1)), q50=float(np.median(tau)), q95=float(np.quantile(tau, .95)),
                            q99=float(np.quantile(tau, .99)), maximum_tau=float(tau.max()),
                            quantile_width_decades=float(np.log10(np.quantile(tau, .99)/np.quantile(tau, .1))))
                current["full_ccdf"] = ccdf(tau, full_grid)
                if inside.any():
                    current["conditional_ccdf"] = ccdf(tau[inside], tail_grid)
                if resolved:
                    current["model_ccdf"] = pareto_survival(tail_grid, fit["beta_hat"], lower, upper)
                for threshold in TAIL_CUTOFFS:
                    subset = (tau > threshold) & (tau < upper)
                    refit = fitted_law(tau[subset], {**cfg, "tau_min": threshold})
                    enough = subset.any(axis=0).sum() >= cfg["minimum_tail_units"]
                    cutoffs.append(dict(control_index=item["control_index"], control=item["control"], seed=item["seed"],
                                        lower=threshold, upper=upper, n_tail_neurons=int(subset.any(axis=0).sum()),
                                        tail_mass=float(subset.mean()), beta=refit["beta_hat"],
                                        family_ks=refit["family_ks"],
                                        resolved=bool(refit["numerical_resolved"] and enough)))
        rows.append(item)
        for key in curves:
            curves[key].append(current[key])
    curves = {k: np.asarray(v) for k, v in curves.items()}
    groups = []
    rng = np.random.default_rng(20261022)
    for c, eta in enumerate(cfg["control_values"]):
        group = [r for r in rows if r["control_index"] == c]
        resolved = [r for r in group if r["model_resolved"]]
        raw = [r for r in group if r["raw_status"] == "finite_positive"]
        median = float(np.median([r["q50"] for r in resolved])) if resolved else None
        groups.append(dict(control_index=c, control=eta, planned=len(group), raw_available=len(raw),
                           model_resolved=len(resolved), family_tolerance=cfg["family_ks_tolerance"],
                           family_tolerance_passes=sum(bool(r["family_adequate"]) for r in resolved),
                           plot_n=len(resolved), omitted_unresolved=len(raw)-len(resolved),
                           prototype=dict(type="median_matched_exponential", median_tau=median,
                                          scale=median/np.log(2.) if median else None, is_empirical=False,
                                          matching_population="median of network medians among displayed resolved spectra"),
                           raw_statistics={key: _stats([r.get(key) for r in raw], rng) for key in
                                           ("q50", "q95", "quantile_width_decades", "tail_mass", "fraction_above_or_at_upper")},
                           resolved_model_statistics={key: _stats([r.get(key) for r in resolved], rng)
                                                      for key in ("beta", "family_ks", "variance_ratio")},
                           cutoff_sensitivity=[dict(lower=t, n_resolved=sum(r["resolved"] for r in cutoffs if r["control_index"] == c and r["lower"] == t),
                               beta=_stats([r["beta"] for r in cutoffs if r["control_index"] == c and r["lower"] == t and r["resolved"]], rng),
                               family_ks=_stats([r["family_ks"] for r in cutoffs if r["control_index"] == c and r["lower"] == t and r["resolved"]], rng))
                                               for t in TAIL_CUTOFFS]))
    summary = dict(experiment=experiment, source=str(root), groups=groups,
                   observation=f"unperturbed center at {cfg['primary_response_time']} further optimizer updates" if experiment == "exp0" else "fresh validation origins; per-case optimizer steps are recorded in per_seed.csv",
                   population="all neurons, all snapshots equally weighted within each seed; equal seed weights between networks",
                   fixed_tail_support=[lower, upper],
                   figure_population="numerically resolved spectral fits; full unconditioned CCDFs; unresolved cases omitted from display but retained in audit arrays and planned denominators",
                   reference_scope="Analytic median-matched exponential time-scale distribution; illustrative light-tailed prototype, not a trained collapsed network or an inferred stationary law",
                   uncertainty="pointwise 10–90% between-seed spread in figures; percentile bootstrap 95% CIs of seed means in JSON, conditional on available spectra",
                   scope="Post-run spectrum diagnostic. No coupling envelope is measured or presented. No seed replacement or revised experimental endpoint.",
                   input_sha256=hashes)
    out = root/"spectral_regime"
    out.mkdir(exist_ok=True)
    _write_csv(out/"per_seed.csv", rows)
    _write_csv(out/"tail_cutoff_sensitivity.csv", cutoffs)
    prototype_curves = np.array([light_tailed_reference(full_grid, g["prototype"]["median_tau"])
                                if g["prototype"]["median_tau"] else np.full_like(full_grid, np.nan) for g in groups])
    np.savez_compressed(out/"curves.npz", **curves, full_tau_grid=full_grid, tail_tau_grid=tail_grid,
                        control_index=[r["control_index"] for r in rows], replica=[r["replica"] for r in rows],
                        model_resolved=[r["model_resolved"] for r in rows],
                        plot_included=[r["plot_included"] for r in rows], prototype_ccdf=prototype_curves)
    figures = render(out, summary, rows, curves, full_grid, tail_grid, dpi)
    summary["source_sha256"] = {str(p.relative_to(Path(__file__).resolve().parents[2])): _sha(p) for p in
                                (Path(__file__).resolve(), Path(__file__).resolve().parents[1]/"core/rnn_command.py",
                                 Path(__file__).resolve().parents[1]/"core/measurement.py",
                                 Path(__file__).resolve().parents[1]/"core/forced_spectrum.py")}
    summary["png_dpi"] = dpi
    summary["figure_sha256"] = {f: _sha(out/f) for f in figures}
    (out/"summary.json").write_text(json.dumps(_clean(summary), indent=2, allow_nan=False)+"\n")
    write_report(out, summary)
    # Retire only named outputs of the superseded reconstructed-envelope view.
    for name in (experiment+"_regime_envelopes.png", "envelope_fits.csv"):
        (out/name).unlink(missing_ok=True)
    if paper_dir:
        paper_dir = Path(paper_dir)
        paper_dir.mkdir(parents=True, exist_ok=True)
        for name in figures:
            shutil.copy2(out/name, paper_dir/name)
        (paper_dir/(experiment+"_regime_envelopes.png")).unlink(missing_ok=True)
    return summary


def render(out, summary, rows, curves, full_grid, tail_grid, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titlesize": 8,
                         "font.family": "serif", "mathtext.fontset": "stix"})
    controls = summary["groups"]
    colors = ["#247a78", "#ce7730", "#725c9c", "#336eaa"]
    # Match the manuscript's approximately 160 mm inclusion width so that
    # labels retain their intended point size after inclusion.
    fig, axes = plt.subplots(1, len(controls), figsize=(6.3, 2.9), squeeze=False)
    for c, group in enumerate(controls):
        ax = axes[0, c]
        ids = [i for i, row in enumerate(rows) if row["control_index"] == c and row["plot_included"]]
        for i in ids:
            values = curves["full_ccdf"][i]
            ax.plot(full_grid, np.where(values > 0, values, np.nan), color=colors[c % len(colors)], alpha=.22, lw=.7)
        if ids:
            quantiles = np.quantile(curves["full_ccdf"][ids], [.1, .5, .9], axis=0)
            quantiles = np.where(quantiles > 0, quantiles, np.nan)
            ax.fill_between(full_grid, quantiles[0], quantiles[2], color=colors[c % len(colors)], alpha=.13)
            ax.plot(full_grid, quantiles[1], color="black", lw=1.8)
            reference = light_tailed_reference(full_grid, group["prototype"]["median_tau"])
            ax.plot(full_grid, np.where(reference > 0, reference, np.nan),
                    color="#ad5921", ls="--", lw=1.8)
        ax.set(xscale="log", yscale="log", xlim=(1, 1e7), ylim=(1e-4, 1.1),
               xlabel=r"Time scale $\tau$",
               title=rf"$\eta_G={group['control']:g}$"+f"\n{group['plot_n']}/{group['planned']} spectra shown")
        ax.grid(alpha=.15)
    axes[0, 0].set_ylabel("Empirical CCDF")
    handles = [Line2D([], [], color="gray", alpha=.6, lw=.8, label="Individual networks"),
               Line2D([], [], color="black", lw=1.8, label="Median CCDF"),
               Patch(facecolor="gray", alpha=.18, label="10–90% between-network spread"),
               Line2D([], [], color="#ad5921", ls="--", lw=1.8, label="Median-matched exponential reference")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .995),
               ncol=2, frameon=False, fontsize=7.5, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, .975, .83), pad=.6, w_pad=.5)
    # Keep archive/CLI identifiers stable while numbering publication figures.
    figure_prefix = {"exp0": "exp1", "exp1": "exp2"}[summary["experiment"]]
    name = figure_prefix+"_regime_spectra.png"
    fig.savefig(out/name, dpi=dpi)
    plt.close(fig)
    return [name]


def write_report(out, summary):
    experiment_name = ("Sensitivity decoupling" if summary["experiment"] == "exp0"
                       else "Acquisition and maintenance")
    lines = [f"# {experiment_name}: spectral-regime evidence", "", summary["scope"], "",
             f"Observation: {summary['observation']}. {summary['population']}.", "",
             "## Figure and illustrative reference", "",
             "The single-row figure shows full empirical CCDFs computed directly from the archived all-neuron transport time scales. "
             "There is no conditioning on a time-scale window in the plotted empirical curves. "
             "Each panel includes a median-matched exponential survival curve S(t)=exp(-log(2)*t/m), "
             "where m is the median of the network-level median time scales among the displayed cases. "
             "This analytic light-tailed prototype illustrates the qualitative contrast with a collapsed-like narrow spectrum "
             "while controlling its central scale. It is not a trained collapsed network, a fitted alternative model, "
             "or the stationary law predicted for this actuator. It is not evidence of an observed transition between phases.", "",
             "The figure excludes cases with numerically unresolved fitted exponents from both individual curves and displayed summaries. "
             "It does not exclude resolved cases merely for failing the family-adequacy tolerance. "
             "The displayed/planned count is stated in each panel. All original records, including unresolved, invalid and missing cases, "
             "remain in per_seed.csv and curves.npz; plot_included identifies the display subset. "
             "This presentation choice changes no experimental outcome or planned denominator.", "",
             "## All planned cases", "",
             "| ηG | Raw / planned | Shown / planned | Unresolved raw omitted | Missing or invalid | Reference median m |",
             "|---|---|---|---|---|---|"]
    def f(value):
        return "unresolved" if value is None else f"{value:.4g}"
    for g in summary["groups"]:
        lines.append(f"| {g['control']:g} | {g['raw_available']}/{g['planned']} | {g['plot_n']}/{g['planned']} | "
                     f"{g['omitted_unresolved']} | {g['planned']-g['raw_available']} | {f(g['prototype']['median_tau'])} |")
    lines += ["", summary["uncertainty"]+". Bootstrap units are whole networks, not neurons or snapshots. "
              "Raw-spectrum statistics below include every finite positive spectrum; the plotted subset is separately identified. "
              "The controls share seed identities; no independent-control significance claim is made.", "",
              "## Fixed-window diagnostic retained outside the figure", "",
              "The former bottom panels compared the conditional spectrum with the exact truncated-Pareto model. "
              "Their purpose was to expose model mismatch, not to supply an additional spectral observation. "
              "That check is retained numerically here and in the CSV/NPZ artifacts, while the figure focuses on the empirical CCDFs. "
              "The existing KS tolerance is a diagnostic threshold, not a fitted goodness-of-fit p-value.", "",
              "| ηG | KS tolerance passes / planned | Median β | Median KS | Median variance/model ratio | Median q95 | Median q10–q99 width (decades) |",
              "|---|---|---|---|---|---|---|"]
    for g in summary["groups"]:
        m, r = g["resolved_model_statistics"], g["raw_statistics"]
        lines.append(f"| {g['control']:g} | {g['family_tolerance_passes']}/{g['planned']} | {f(m['beta']['median'])} | "
                     f"{f(m['family_ks']['median'])} | {f(m['variance_ratio']['median'])} | {f(r['q95']['median'])} | "
                     f"{f(r['quantile_width_decades']['median'])} |")
    lines += ["", "The fixed open spectral interval is 10<tau<120000. Its upper endpoint is an analysis boundary; "
              "Transport spectra in the sensitivity-decoupling experiment can exceed it. The full empirical CCDF includes observations outside this interval without clipping. "
              "The diagnostic model is the exact truncated-Pareto CCDF, not a straight line continued to the cutoff. "
              "The exploratory lower-cutoff sweep (10,30,100,300,1000; unchanged upper bound) reports retained tail mass and unit counts. "
              "It does not replace the exponent used in the experiments.", "",
              "| ηG | Median β at lower cutoffs 10; 30; 100; 300; 1000 | Resolved fits at those cutoffs |",
              "|---|---|---|"]
    for g in summary["groups"]:
        lines.append(f"| {g['control']:g} | "+"; ".join(f(s["beta"]["median"]) for s in g["cutoff_sensitivity"])+
                     " | "+"; ".join(str(s["n_resolved"]) for s in g["cutoff_sensitivity"])+" |")
    lines += ["", "## Interpretation limits", "",
              "Increasing diffusion produces broader spectra with substantially more long-time-scale mass than the illustrative "
              "median-matched exponential. This supports broad multiscale spectra. The comparison with one light-tailed prototype "
              "does not identify a unique tail family or prove an asymptotic power law. The cutoff sensitivity and model mismatch "
              "remain part of the evidence even though they are no longer drawn below the CCDFs.", "",
              "These are late-training, training-condition spectra. The saved early/origin windows are already after training; "
              "they do not demonstrate entry from a collapsed initialization. Reset-probe histories differ between sensitivity decoupling and acquisition/maintenance; "
              "neither archive establishes the long-drive stationary law merely from these short snapshots. "
              "The actuator is the diffusion-only analogue described in the manuscript, outside the formal jump-active domain. "
              "No direct coupling envelope was archived, so reconstructed retention envelopes are not presented as experimental evidence.", "",
              "Source hashes, per-case rows, full plotting arrays, prototype parameters and figure hashes are saved beside this report. "
              "No simulations, experimental verdicts or training sources were changed."]
    (out/"report.md").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("exp0", "exp1"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    summary = analyze(args.run_dir, args.experiment, args.dpi, args.paper_dir)
    for group in summary["groups"]:
        print(f"{args.experiment} eta={group['control']:g}: raw {group['raw_available']}/{group['planned']}, "
              f"resolved spectra {group['model_resolved']}/{group['planned']}, "
              f"plotted {group['plot_n']}/{group['planned']}")
    print(f"Wrote {args.run_dir/'spectral_regime'}")


if __name__ == "__main__":
    main()
