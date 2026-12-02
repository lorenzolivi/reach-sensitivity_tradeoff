"""Estimate one uniformly measured frontier and its adjacent paired exchange rates.

The five previously declared instrument comparisons are retained as audit tables.

Run from the project root with python -m rstlib.analysis.navigation_reach_validation.
Outputs are derived products beside the extension's immutable rnn/ bank.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from diagnostics import navigation_local_exchange as exchange
from rstlib.analysis.navigation_front_figure import _resolved_boundary
from rstlib.analysis.plot_navigation_front import load_validation, _write_json, _write_csv
from rstlib.core import navigation_reach_extension_artifacts as artifacts
from rstlib.core import navigation_storage as storage
from rstlib.core.io_utils import resolve_navigation_run
from rstlib.core.navigation_observations import summarize_scores
from rstlib.core.rnn_navigation import content_hash


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "protocols/exp3/reach_validation.json"
DECLARATION = PROTOCOL.with_name("reach_validation_analysis.md")
FRONT_DECLARATION = PROTOCOL.with_name("uniform_front_analysis.md")
P1, P2, P3 = "k002_e000", "k002_e001", "k002_e002"
SEGMENTS = (
    (P1, P2, "main", "diffusion"), (P2, P3, "main", "diffusion"),
    (P2, "k001_e000", "descriptive", "diagonal"),
    ("k001_e000", "k001_e001", "descriptive", "diffusion"),
    (P3, "k002_e003", "descriptive", "diffusion"),
)


def _measurement(row):
    """Rebuild the conditional score bands and mean crossing from the eight streams."""
    if row["status"] != "complete":
        return {}
    recipe = row["recipe"]
    evaluations = row["evaluations"]
    values = np.asarray([ev["scores"] for ev in evaluations], float)
    if ([ev["stream"] for ev in evaluations] != list(range(8))
            or values.shape != (8, 1, len(recipe["taus"]))
            or recipe["total_fitting_samples"] != [49152]):
        raise ValueError("unexpected reach instrument or test stream order")
    return summarize_scores(recipe["taus"], values[:, 0], recipe["threshold"],
                            primary_tau=recipe["primary_tau"], alpha=recipe["alpha"])


def _network_summary(precision):
    if not precision:
        return dict(status="unavailable", horizon=None, band_lower=None, band_upper=None,
                    log_reach=None, log_reach_lower="-inf", log_reach_upper="inf")
    curves = np.asarray(precision["replicate_scores"])
    horizon = exchange.horizon_summary(precision["taus"], curves.mean(axis=0), precision["threshold"])
    band = precision["uncertainty_horizon"]
    return dict(status="point" if horizon["horizon"] is not None else horizon["status"],
                horizon=horizon["horizon"], band_lower=band["lower"], band_upper=band["upper"],
                **{k: horizon[k] for k in ("log_reach", "log_reach_lower", "log_reach_upper")})


def _join(extended_rows, chart, seeds, controls, *, compare_original=True):
    originals = {(r["candidate_id"], r["seed"]): r for r in chart}
    keys = {(cid, seed) for cid in controls for seed in seeds}
    if len(seeds) != 24 or {(r["candidate_id"], r["seed"]) for r in extended_rows} != keys:
        raise ValueError("cohort differs from the six controls and 24 frozen chart seeds")
    native, extended, points, histories = [], [], [], {}
    for row in extended_rows:
        cid, seed = row["candidate_id"], row["seed"]
        origin = originals[cid, seed]
        if (any(row[k] != origin[k] for k in ("kappa_act", "eta_G"))
                or row.get("origin_model_sha256") != origin.get("origin_model_sha256")
                or row.get("optimizer_updates") != 0):
            raise storage.CheckpointIntegrityError("origin identity or update count differs")
        precision = _measurement(row)
        if precision:
            if not row["origin_model_sha256"]:
                raise storage.CheckpointIntegrityError("completed measurement lacks model identity")
            if row["history_hashes"] != histories.setdefault(seed, row["history_hashes"]):
                raise storage.CheckpointIntegrityError("control pairing of input histories differs")
        extended.append(dict(origin, reach_precision=precision, kernel_numerical_resolved=bool(precision)))
        after = _network_summary(precision)
        if compare_original:
            native.append(origin)
            scores = origin.get("reach_precision") or {}
            before = _network_summary(scores if origin.get("kernel_numerical_resolved", bool(scores)) else {})
            after.update({"original_" + k: v for k, v in before.items()})
        fit = (row.get("matched_spectrum") or {}).get("pooled_fit", {})
        information = origin.get("information_diagnostic")
        resolved = origin.get("origin_numerical_resolved", origin.get("numerical_resolved")) is True
        resolved = resolved and information is not None and information > 0
        points.append(dict(control_id=cid, seed=seed, origin_model_sha256=row["origin_model_sha256"],
            log_stability=-math.log(origin["information_diagnostic"]) if resolved else None,
            chart_family_adequate=origin.get("family_adequate"),
            matched_family_adequate=fit.get("family_adequate"), matched_numerical_resolved=fit.get("numerical_resolved"),
            **after))
    return native, extended, points


def _rate_table(result):
    rates = []
    for contrast in result["contrasts"]:
        rates.append({k: contrast[k] for k in (
            "role", "first_control", "second_control", "median_per_seed_exchange",
            "median_mean_curve_point_lower", "median_mean_curve_point_upper",
            "nested_median_exchange_lower", "nested_median_exchange_upper", "median_model_reference",
            "median_model_reference_lower", "median_model_reference_upper")})
    for rate in rates:
        counts = Counter()
        for pair in result["seed_pairs"]:
            if (pair["first_control"], pair["second_control"]) != (rate["first_control"], rate["second_control"]):
                continue
            denominator = pair["delta_log_stability"]
            valid = denominator is not None and abs(denominator) > 1e-12
            counts["n_valid_denominators"] += valid
            unavailable = not valid or "unavailable" in (pair["first_horizon_status"], pair["second_horizon_status"])
            lower, upper = exchange._ratio_draw_bounds(float(pair["delta_log_reach_lower"]),
                float(pair["delta_log_reach_upper"]), float(denominator) if valid else math.nan)
            point = np.isfinite([lower, upper]).all() and abs(upper-lower) <= 1e-12
            counts["n_unavailable" if unavailable else "n_point" if point else "n_interval"] += 1
            pair.update(rate_lower=exchange._clean(lower.item()), rate_upper=exchange._clean(upper.item()))
        rate.update({k: counts[k] for k in ("n_valid_denominators", "n_point", "n_interval", "n_unavailable")})
    return rates


def _census(points, cid, *, compare_original=True):
    rows = [p for p in points if p["control_id"] == cid]
    row = dict(control_id=cid, n=len(rows))
    if compare_original:
        transitions = Counter((p["original_status"], p["status"]) for p in rows)
        row.update(newly_identified=sum(n for (a, b), n in transitions.items() if a != "point" and b == "point"),
                   newly_unresolved=sum(n for (a, b), n in transitions.items() if a == "point" and b != "point"))
    row.update(chart_family_adequate=sum(p["chart_family_adequate"] is True for p in rows),
               matched_family_adequate=sum(p["matched_family_adequate"] is True for p in rows),
               matched_numerical_resolved=sum(p["matched_numerical_resolved"] is True for p in rows))
    for prefix in (("original_", "") if compare_original else ("",)):
        statuses = Counter(p[prefix+"status"] for p in rows)
        row.update({prefix+s: statuses[s] for s in ("point", "right_censored", "left_censored", "nonmonotone", "unavailable")})
        row[prefix+"finite_band_upper"] = sum(p[prefix+"band_upper"] is not None for p in rows)
        row[prefix+"open_band_upper"] = len(rows)-statuses["unavailable"]-row[prefix+"finite_band_upper"]
    if compare_original:
        row["transitions"] = {a+" to "+b: n for (a,b), n in sorted(transitions.items())}
    return row


def _front_comparisons(controls, frozen_chart):
    admissible = {row["candidate_id"]: row["qualified"] for row in frozen_chart["rows"]}
    for row in controls:
        row["development_admissible"] = admissible[row["control_id"]]
    eligible = [row for row in controls if row["development_admissible"] is True]
    vertices = [row["control_id"] for row in _resolved_boundary(eligible)]
    edges = [dict(first_control=a, second_control=b, path_axis="front", role="front", front_pair=True)
             for a, b in zip(vertices, vertices[1:])]
    return vertices, edges


def analyze(results_root, source=None, output=None, *, publication_only=False):
    root = Path(results_root).resolve()
    source = Path(source or resolve_navigation_run(root, "reach_validation", "full")).resolve()
    output = Path(output or source.parent / ("paper_front" if publication_only else "paired_analysis")).resolve()
    values = artifacts.load(source)
    plan, summary = values["plan"], values["summary"]
    chart = load_validation(root, "full")
    bank = chart["sources"][0]
    protocol = plan["protocol"]
    historical_protocol = json.loads(PROTOCOL.read_text())
    evidence = plan["calibration_evidence"]
    calibration = resolve_navigation_run(root, "reach_calibration", "full")
    calibration_summary = storage.read_json(calibration/"summary.json.gz")
    calibration_plan = storage.read_json(calibration/"plan.json.gz")
    for protected in (source, bank, calibration):
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError("paired analysis requires a directory separate from the source banks")
    if (any(protocol[k] != historical_protocol[k] for k in ("phase", "contract", "selection", "readout"))
            or plan["phase"] != "validation"
            or plan["protocol_sha256"] != content_hash(protocol)
            or storage._sha_file(DECLARATION) not in protocol["notes"]
            or (protocol != historical_protocol and storage._sha_file(FRONT_DECLARATION) not in protocol["notes"])
            or protocol["calibration_evidence"]["sha256"] != evidence["sha256"]
            or storage._sha_file(calibration/"summary.json.gz") != evidence["sha256"]
            or calibration_summary["plan_sha256"] != evidence["plan_sha256"]
            or calibration_summary["status"] != "complete" or calibration_plan["phase"] != "calibration"
            or content_hash(calibration_plan) != calibration_summary["plan_sha256"]
            or calibration_plan["settings"]["readout"] != plan["settings"]["readout"]
            or summary["optimizer_updates"] != 0
            or plan["parent_records_sha256"] != content_hash(chart["records"])
            or values["reach_extension_identity"]["parent_manifest_sha256"] != storage._sha_file(bank/"network_manifest.json.gz")):
        raise storage.CheckpointIntegrityError("validation source, protocol or calibration identity differs")
    ids = protocol["selection"]["candidate_ids"]
    native, extended, points = _join(values["results"], chart["records"], chart["seeds"], ids,
                                      compare_original=not publication_only)
    window = [plan["spectral_support"][k] for k in ("tau_min", "tau_max")]
    opts = dict(replicates=2000, seed=20261427)
    vertices = []

    def adjacent_controls(rows):
        # Record the observed front, including a possible single vertex with no edges.
        boundary, edges = _front_comparisons(rows, chart["front"])
        vertices.extend(boundary)
        return edges

    front = exchange.analyze(extended, [P1, P2, P3], window, comparisons=adjacent_controls, **opts)
    controls = front["controls"]
    census = [_census(points, cid, compare_original=not publication_only) for cid in ids]
    sampled_controls = [
        dict(control_id=row["candidate_id"], kappa=row["kappa_act"], eta=row["eta_G"],
             remeasured=row["candidate_id"] in ids)
        for row in sorted(chart["candidates"], key=lambda c: (c["kappa_act"], c["eta_G"]))
    ]
    summary_fields = ("alpha", "test_samples", "warmup_steps", "taus", "fitting_blocks", "ridge")
    tables = dict(controls=controls, network_points=points, census=census,
                  front_contrasts=_rate_table(front), front_seed_pairs=front["seed_pairs"])
    if publication_only:
        for row in controls:
            del row["on_registered_front"]
            row["on_empirical_front"] = row["control_id"] in vertices
    else:
        comparisons = [dict(first_control=a, second_control=b, path_axis=axis, role=role,
                            front_pair=(role=="main")) for a,b,role,axis in SEGMENTS]
        prior = exchange.analyze(native, [P1,P2,P3], window, comparisons=comparisons, **opts)
        current = exchange.analyze(extended, [P1,P2,P3], window, comparisons=comparisons, **opts)
        tables.update(contrasts=_rate_table(current), seed_pairs=current["seed_pairs"],
                      original_controls=prior["controls"], original_contrasts=_rate_table(prior))
    report = dict(**tables, sampled_controls=sampled_controls, boundary=vertices,
        front_scope="Development-admissible controls measured with a common probe; observed adjacency held fixed for pointwise rate intervals.",
        front_declaration_at_measurement=(storage._sha_file(FRONT_DECLARATION) in protocol["notes"]),
        recipe={k: plan["settings"]["readout"][k] for k in summary_fields},
        bootstrap={k: front["metadata"][k] for k in ("bootstrap", "bootstrap_seed", "bootstrap_replicates",
            "percentile_method", "coordinate_medians", "bounds", "uncertainty_scope", "infinity_encoding")},
        provenance=dict(phase=plan["phase"], summary=summary, parent_bank=plan["parent_records_sha256"],
            sha256={str(p.relative_to(root) if p.is_relative_to(root) else p):storage._sha_file(p) for p in
                [source/(name+".json.gz") for name in values]+[calibration/"summary.json.gz",
                bank/"bank_records.json.gz", storage.resolve_artifact(bank/"candidates.json")]},
            protocol_sha256=plan["protocol_sha256"], declaration_sha256=storage._sha_file(DECLARATION),
            front_declaration_sha256=storage._sha_file(FRONT_DECLARATION),
            analysis_code_sha256={p.name:storage._sha_file(p) for p in (Path(__file__), Path(exchange.__file__))}))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        _write_csv(output/(name+".csv"), rows)
    _write_json(output/"reach_validation.json", report)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT/"results")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--publication-only", action="store_true", help="write only the uniform front and its paired rates")
    args = parser.parse_args()
    print(analyze(args.results_root, args.source, args.output, publication_only=args.publication_only))
