"""Saved-spectrum CCDFs for navigation development or explicit validation.

Run from the project root with python -m diagnostics.navigation_spectral_ccdf.
"""
import argparse
import csv
import gzip
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

from rstlib.analysis.spectral_regime import ccdf, light_tailed_reference


ROOT = Path(__file__).resolve().parents[1]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validation_origins(archive, bundle):
    """Keep every frozen planned case; never select spectra by fitted exponent."""
    archive = Path(archive)
    candidates, seeds = bundle["candidates"], bundle["seeds"]
    cfg = bundle["cfg"]
    if cfg["navigation"]["stage"] != "validation":
        raise ValueError("Validation spectra require the validation stage")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate planned validation seed")
    planned = {(c["candidate_id"], seed) for c in candidates for seed in seeds}
    by_id = {c["candidate_id"]: c for c in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("Duplicate planned validation control")
    if len({(c["kappa_act"], c["eta_G"]) for c in candidates}) != len(candidates):
        raise ValueError("Duplicate planned validation control coordinates")
    indexed = {}
    for row in bundle["records"]:
        key = row["candidate_id"], row["seed"]
        if row["stage"] != "validation" or key in indexed or key not in planned:
            raise ValueError("Unexpected stage, control/seed or duplicate validation origin")
        indexed[key] = row
    if set(indexed) != planned:
        raise ValueError("Incomplete planned validation grid")
    shape = (cfg["navigation"]["frozen_spectrum_snapshots"], cfg["shared"]["hidden_size"])
    groups, records, hashes = defaultdict(dict), [], {}
    for candidate in candidates:
        control = candidate["kappa_act"], candidate["eta_G"]
        groups[control]  # Retain a control even if every spectrum is unavailable.
        for seed in seeds:
            row = indexed[candidate["candidate_id"], seed]
            if (row["kappa_act"], row["eta_G"]) != control:
                raise ValueError("Validation control coordinates differ from the frozen grid")
            if row["status"] not in ("complete", "numerical_failure"):
                raise ValueError("Validation case has no terminal status")
            rel = f"measurements/{candidate['candidate_id']}_s{seed}_frozen.npz"
            path = archive/rel
            item = dict(candidate_id=candidate["candidate_id"], seed=seed,
                        kappa_act=control[0], eta_G=control[1], status=row["status"],
                        failure_id=row.get("failure_id"), source=rel,
                        spectrum_available=False, raw_status="unavailable_after_numerical_failure")
            if not path.exists():
                if row["status"] != "numerical_failure":
                    raise ValueError(f"Missing spectrum for completed validation origin: {path}")
                records.append(item)
                continue
            with np.load(path, allow_pickle=False) as data:
                tau = np.array(data["tau_all"], dtype=float)
                if (str(data["model_sha256"].item()) != row.get("origin_model_sha256")
                        or str(data["spectrum_contract"].item()) != "frozen_weights_independent_input_batches"):
                    raise ValueError(f"Frozen spectrum identity mismatch: {path}")
            if tau.shape != shape or not np.all(np.isfinite(tau) & (tau > 0)):
                raise ValueError(f"Invalid frozen-origin spectrum: {path}")
            hashes[rel] = _sha(path)
            groups[control][seed] = tau.ravel()
            item.update(spectrum_available=True, raw_status="finite_positive",
                        model_sha256=row["origin_model_sha256"], n_values=int(tau.size),
                        minimum_tau=float(tau.min()), maximum_tau=float(tau.max()),
                        median_tau=float(np.median(tau)),
                        fraction_above_tail_window=float(np.mean(tau >= cfg["shared"]["tau_max"])))
            records.append(item)
    return groups, records, hashes


def _validation_curves(groups, records, candidates, seeds):
    x = np.unique(np.r_[np.geomspace(.1, 2000, 501), 10.0])
    reference = light_tailed_reference(x, 1.)
    controls, curves = [], []
    for candidate in candidates:
        control = candidate["kappa_act"], candidate["eta_G"]
        networks = groups[control]
        rows = [r for r in records if r["candidate_id"] == candidate["candidate_id"]]
        median_tau = float(np.median([np.median(tau) for tau in networks.values()])) if networks else None
        median_curve = (np.median([ccdf(tau, median_tau*x) for tau in networks.values()], axis=0)
                        if networks else np.full_like(x, np.nan))
        value = float(median_curve[np.searchsorted(x, 10.)]) if networks else None
        controls.append(dict(candidate_id=candidate["candidate_id"], kappa_act=control[0], eta_G=control[1],
            n_planned=len(seeds), n_available=len(networks),
            n_numerical_failures=sum(r["status"] == "numerical_failure" for r in rows),
            unavailable_seed_ids=[r["seed"] for r in rows if not r["spectrum_available"]],
            available_seed_ids=sorted(networks), median_tau=median_tau,
            ccdf_at_ten_control_medians=value, exponential_reference_at_ten=2.**-10,
            empirical_to_exponential_ratio=None if value is None else value/(2.**-10)))
        curves.append(median_curve)
    return x, reference, controls, np.asarray(curves)


def _render_validation(x, reference, controls, curves, path, dpi):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    drifts = sorted({r["kappa_act"] for r in controls})
    added = [r for r in controls if r["candidate_id"].startswith("fiber_")]
    if len(added) != 1:
        raise ValueError("Expected one registered added control in the navigation chart")
    added_id = added[0]["candidate_id"]
    diffusions = sorted({r["eta_G"] for r in controls if r["candidate_id"] != added_id})
    colors = dict(zip(diffusions, plt.get_cmap("viridis")(np.linspace(.08, .84, len(diffusions)))))
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, len(drifts), figsize=(6.3, 3.6), sharex=True, sharey=True, squeeze=False)
        for drift, ax in zip(drifts, axes[0]):
            rows = [r for r in controls if r["kappa_act"] == drift]
            for row, curve in zip(controls, curves):
                if row["kappa_act"] != drift:
                    continue
                is_added = row["candidate_id"] == added_id
                ax.plot(x, np.where(curve > 0, curve, np.nan),
                        color="#252525" if is_added else colors[row["eta_G"]],
                        ls=(0, (1, 1.25)) if is_added else "-", lw=1.45 if is_added else 1.15,
                        zorder=4 if is_added else 2)
            ax.plot(x, np.where(reference >= 5e-5, reference, np.nan), color="#ad5921", ls="--", lw=1.65, zorder=5)
            counts = sorted({r["n_available"] for r in rows})
            n = str(counts[0]) if len(counts) == 1 else f"{counts[0]}–{counts[-1]}"
            ax.set(xscale="log", yscale="log", xlim=(x[0], x[-1]), ylim=(5e-5, 1.12))
            ax.set_title(rf"$\kappa_{{\rm act}}={drift:g}$"+f"\n{n} of {rows[0]['n_planned']} per control",
                         fontsize=8.5)
            ax.set_xticks([.1, 1, 10, 100, 1000]); ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
            ax.grid(alpha=.15)
        axes[0, 0].set_ylabel("Median empirical CCDF")
        fig.supxlabel(r"Time scale relative to the control median, $\tau/m_a$", y=.035, fontsize=8.5)
        available, planned = sum(r["n_available"] for r in controls), sum(r["n_planned"] for r in controls)
        fig.suptitle(f"Validation · {available}/{planned} origin spectra; {planned-available} unavailable", y=.995, fontsize=9)
        keys = [Line2D([], [], color=colors[v], lw=1.8, label=f"{v:.3g}") for v in diffusions]
        fig.legend(handles=keys, title=r"Gate diffusion, $\eta_G$", loc="upper center",
                   bbox_to_anchor=(.51, .945), ncol=len(keys), fontsize=7.5, title_fontsize=8.5,
                   frameon=False, handlelength=1.5, handletextpad=.4, columnspacing=1.05)
        comparisons = [Line2D([], [], color="#252525", ls=(0, (1, 1.25)), lw=1.55,
                              label=rf"Added control ($\eta_G={added[0]['eta_G']:.5f}$)"),
                       Line2D([], [], color="#ad5921", ls="--", lw=1.65,
                              label=r"Median-matched exponential ($2^{-\tau/m_a}$)")]
        fig.legend(handles=comparisons, loc="upper center", bbox_to_anchor=(.51, .80), ncol=2, fontsize=7.5, frameon=False)
        fig.subplots_adjust(left=.095, right=.99, bottom=.18, top=.635, wspace=.18)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)


def analyze_validation(run_dir, output_dir=None, dpi=600, paper_dir=None):
    """Verify validation metadata, then summarize immutable frozen-origin spectra."""
    from rstlib.analysis.plot_navigation_front import load_validation
    from rstlib.core.navigation_storage import resolve_artifact

    run_dir = Path(run_dir).resolve()
    if dpi < 400:
        raise ValueError("Publication figures require at least 400 dpi")
    bundle = load_validation(run_dir.parent.parent, "full")
    if Path(bundle["sources"][0]).resolve() != run_dir:
        raise ValueError("Requested archive differs from the verified validation bank")
    groups, rows, hashes = _validation_origins(run_dir, bundle)
    x, reference, controls, curves = _validation_curves(groups, rows, bundle["candidates"], bundle["seeds"])
    for name in ("resolved_config.json", "bank_records.json", "candidates.json", "frozen_navigation.json", "network_manifest.json"):
        path = resolve_artifact(run_dir/name)
        hashes[str(path.relative_to(run_dir))] = _sha(path)
    values = [r["ccdf_at_ten_control_medians"] for r in controls if r["n_available"]]
    report = dict(phase="validation", source=str(run_dir), measurement="frozen_weights_independent_input_batches",
        n_planned=len(rows), n_available=sum(r["spectrum_available"] for r in rows),
        n_numerical_failures=sum(r["status"] == "numerical_failure" for r in rows), n_controls=len(controls),
        planned_seeds=bundle["seeds"], controls=controls,
        unavailable_cases=[r for r in rows if not r["spectrum_available"]],
        ccdf_at_ten_control_medians_range=[min(values), max(values)] if values else None,
        exponential_reference_at_ten=2.**-10,
        empirical_to_exponential_ratio_range=[min(values)/(2.**-10), max(values)/(2.**-10)] if values else None,
        aggregation="Four frozen-weight reset-batch snapshots pooled within each network; pointwise median across available networks, after common per-control scaling by the median of network medians.",
        missingness="All planned cases are listed. Missing failed-origin spectra remain unavailable; descriptive curves condition on available raw spectra. No fitted-exponent or family-adequacy filter.",
        interpretation="Finite-range excess relative to a median-matched exponential reference; neither a power-law-tail certificate nor an asymptotic anti-collapse proof.",
        development_comparison="Historical development figure uses final-training-observation *_late.npz. Validation uses frozen-weight *_frozen.npz matching its chart measurement; the instruments are not silently equated.",
        verification=bundle["provenance"], input_sha256=hashes)
    out = Path(output_dir or run_dir/"spectral_regime"); out.mkdir(parents=True, exist_ok=True)
    for name, data in (("per_seed.csv", rows), ("controls.csv", controls)):
        with (out/name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(dict.fromkeys(k for row in data for k in row)))
            writer.writeheader(); writer.writerows(data)
    np.savez_compressed(out/"curves.npz", relative_tau_grid=x, exponential_reference=reference,
                        candidate_id=np.asarray([r["candidate_id"] for r in controls]), median_ccdf=curves)
    (out/"summary.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    figure = out/"exp3_regime_spectra.png"
    _render_validation(x, reference, controls, curves, figure, dpi)
    products = [out/name for name in ("per_seed.csv", "controls.csv", "curves.npz", "summary.json", "exp3_regime_spectra.png")]
    provenance = dict(phase="validation", input_sha256=hashes,
        source_sha256={str(Path(__file__).relative_to(ROOT)):_sha(__file__),
                       "rstlib/analysis/spectral_regime.py":_sha(ROOT/"rstlib/analysis/spectral_regime.py")},
        output_sha256={p.name:_sha(p) for p in products}, dpi=dpi, numpy=np.__version__, matplotlib=matplotlib.__version__,
        font_family="serif", mathtext_fontset="stix", no_training=True)
    provenance_path = out/"figure_sources.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True)+"\n")
    if paper_dir is not None:
        target = Path(paper_dir)/figure.name; target.parent.mkdir(parents=True, exist_ok=True)
        previous = _sha(target) if target.exists() else None
        shutil.copy2(figure, target)
        receipt = dict(source=str(figure.resolve()), target=str(target.resolve()),
                       old_sha256=previous, new_sha256=_sha(target), figure_sources_sha256=_sha(provenance_path))
        receipt_path = out/"exp3_regime_spectra_sources.json"
        if receipt_path.exists():
            receipt["previous_export"] = json.loads(receipt_path.read_text())
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    print(f"Validation origins: {report['n_available']}/{report['n_planned']} spectra across {report['n_controls']} controls")
    print(f"At ten control medians: {report['ccdf_at_ten_control_medians_range']}; exponential {2.**-10}")
    return products+[provenance_path]


def load_origins(results):
    """Pool the four late reset-batch snapshots within each development network."""
    groups = defaultdict(dict)
    added_control = None
    for bank in ("development", "fiber"):
        archive = results / f"exp3_navigation_{bank}_full" / "rnn"
        with gzip.open(archive / "bank_records.csv.gz", "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                seed = int(row["seed"])
                control = (float(row["kappa_act"]), float(row["eta_G"]))
                prefix = f"{row['candidate_id']}_s{seed}"
                path = archive / "measurements" / f"{prefix}_late.npz"
                if row["stage"] != "development" or seed in groups[control]:
                    raise ValueError(f"Unexpected stage or duplicate origin: {prefix}")
                with np.load(path, allow_pickle=False) as data:
                    if int(data["training_seed"]) != seed or float(data["origin_control"]) != control[1]:
                        raise ValueError(f"Origin identity mismatch: {path}")
                    tau = data["tau_all"]
                if tau.shape != (4, 2048) or not np.all(np.isfinite(tau) & (tau > 0)):
                    raise ValueError(f"Incomplete late-origin spectrum: {path}")
                groups[control][seed] = tau.ravel()
                if bank == "fiber":
                    if added_control is not None and control != added_control:
                        raise ValueError("Expected a single added control in the fiber archive")
                    added_control = control

    paired_seeds = set(next(iter(groups.values())))
    if (len(groups) != 22 or len(paired_seeds) != 10
            or any(set(members) != paired_seeds for members in groups.values())):
        raise ValueError("Expected 22 controls with the same ten paired development seeds")
    return groups, added_control


def plot(results, output):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    groups, added_control = load_origins(results)
    drifts = sorted({drift for drift, diffusion in groups})
    diffusions = sorted({diffusion for drift, diffusion in groups if (drift, diffusion) != added_control})
    colors = dict(zip(diffusions, plt.get_cmap("viridis")(np.linspace(.08, .84, len(diffusions)))))

    # A common control-specific median rescales both the data and the reference.
    # Include x=10 exactly for the quantitative comparison quoted in the appendix.
    x = np.unique(np.r_[np.geomspace(.1, 2000, 501), 10.0])
    ref = light_tailed_reference(x, 1.)
    ten_median_values = []
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(drifts), figsize=(6.3, 3.13), sharex=True, sharey=True)
    for drift, ax in zip(drifts, axes):
        for control, networks in sorted(groups.items()):
            if drift != control[0]:
                continue
            median_tau = np.median([np.median(tau) for tau in networks.values()])
            curves = [ccdf(tau, median_tau * x) for tau in networks.values()]
            median_curve = np.median(curves, axis=0)
            ten_median_values.append(median_curve[np.searchsorted(x, 10.)])
            if control == added_control:
                ax.plot(x, np.where(median_curve > 0, median_curve, np.nan), color="#252525",
                        ls=(0, (1, 1.25)), lw=1.45, zorder=4)
            else:
                ax.plot(x, np.where(median_curve > 0, median_curve, np.nan), color=colors[control[1]],
                        lw=1.15)
        ax.plot(x, np.where(ref >= 5e-5, ref, np.nan), color="#ad5921", ls="--", lw=1.65, zorder=5)
        ax.set(xscale="log", yscale="log", xlim=(x[0], x[-1]), ylim=(5e-5, 1.12),
               title=rf"$\kappa_{{\rm act}}={drift:g}$")
        ax.set_xticks([.1, 1, 10, 100, 1000])
        ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
        ax.grid(alpha=.15)

    axes[0].set_ylabel("Median empirical CCDF")
    fig.supxlabel(r"Time scale relative to the control median, $\tau/m_a$", y=.035, fontsize=8.5)
    keys = [Line2D([], [], color=colors[value], lw=1.8, label=f"{value:.3g}") for value in diffusions]
    fig.legend(handles=keys, title=r"Gate diffusion, $\eta_G$", loc="upper center",
               bbox_to_anchor=(.51, 1.004), ncol=len(keys), fontsize=7.5, title_fontsize=8.5,
               frameon=False, handlelength=1.5, handletextpad=.4, columnspacing=1.05)
    comparisons = [Line2D([], [], color="#252525", ls=(0, (1, 1.25)), lw=1.55,
                          label=rf"Added control ($\eta_G={added_control[1]:.5f}$)"),
                   Line2D([], [], color="#ad5921", ls="--", lw=1.65,
                          label=r"Median-matched exponential ($2^{-\tau/m_a}$)")]
    fig.legend(handles=comparisons, loc="upper center", bbox_to_anchor=(.51, .843),
               ncol=2, fontsize=7.5, frameon=False)
    fig.subplots_adjust(left=.095, right=.99, bottom=.185, top=.675, wspace=.18)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600)
    plt.close(fig)
    print(f"Full development origins: {sum(map(len, groups.values()))} across {len(groups)} controls")
    print(f"At ten control medians: {min(ten_median_values):.10f} to {max(ten_median_values):.10f}; "
          f"exponential reference {2.**-10:.10f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--phase", choices=("development", "validation"), default="development")
    parser.add_argument("--output", type=Path, help="Development PNG path (legacy default preserved).")
    parser.add_argument("--output-dir", type=Path, help="Validation analysis directory.")
    parser.add_argument("--paper-dir", type=Path, help="Explicit validation PNG export directory.")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    if args.phase == "development":
        if args.output_dir or args.paper_dir or args.dpi != 600:
            parser.error("Development retains its original PNG interface and 600 dpi.")
        plot(args.results, args.output or ROOT / "latex/figures/exp3_regime_spectra.png")
    else:
        if args.output:
            parser.error("Use --output-dir for validation; --output is the legacy development interface.")
        from rstlib.core.io_utils import resolve_navigation_run
        analyze_validation(resolve_navigation_run(args.results, "validation", "full"),
                           args.output_dir, args.dpi, args.paper_dir)
