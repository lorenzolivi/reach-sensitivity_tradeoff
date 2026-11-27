"""Conditional reach precision for navigation banks; no selection itself."""
from pathlib import Path

import numpy as np

from rstlib.experiments.navigation_audit_reach import summarize_scores
from rstlib.experiments.navigation_fit_precision import requested_prefixes, summarize_fit_scores


def reach_precision_report(output, cfg, records, planned_networks):
    """Read only the small score arrays; never reload long raw target streams."""
    output, shared = Path(output), cfg["shared"]
    indexed = {(r["candidate_id"], r["seed"]): r for r in records}
    rows = []
    for network in planned_networks:
        key = (network["candidate_id"], network["seed"])
        record = indexed.get(key, {})
        row = dict(candidate_id=key[0], seed=key[1], status="unavailable",
                   network_status=network["status"])
        path = output / "measurements" / f"{key[0]}_s{key[1]}_kernel.npz"
        if not path.exists() or not record.get("origin_model_sha256"):
            rows.append(dict(row, reason="origin_or_reach_measurement_unavailable"))
            continue
        with np.load(path, allow_pickle=False) as saved:
            fingerprint = str(saved["model_sha256"].item())
            if fingerprint != record["origin_model_sha256"]:
                raise ValueError("reach precision report and origin checkpoint differ")
            taus, scores = saved["taus"], saved["scores"]
            fit_scores = saved["fit_scores"] if "fit_scores" in saved else None
            train_samples = int(saved["train_samples"]) if "train_samples" in saved else None
        if not np.isfinite(scores).all():
            rows.append(dict(row, reason="nonfinite_reach_scores"))
            continue
        primary_tau = 3000. if cfg["profile"] == "full" else float(taus[len(taus)//2])
        if fit_scores is None:
            report = summarize_scores(taus, scores, shared["kernel_threshold"], primary_tau=primary_tau)
            report.update(n_fits=1, score_aggregation="single archived readout",
                          requested_prefix_attainment=requested_prefixes(report["scores"]))
        else:
            if not np.allclose(scores, fit_scores.mean(axis=0), rtol=1e-12, atol=1e-12):
                raise ValueError("saved mean scores differ from the mean individual fit scores")
            report = summarize_fit_scores(taus, fit_scores, shared["kernel_threshold"], primary_tau=primary_tau)
        report.update(train_samples_per_fit=train_samples,
            total_fit_samples=None if train_samples is None else train_samples * report["n_fits"])
        rows.append(dict(row, status="measured", model_sha256=fingerprint,
            **report))
    return dict(contract="fresh_navigation_measured_prefix_precision", planned_networks=len(planned_networks),
        measured_networks=sum(r["status"] == "measured" for r in rows), networks=rows,
        primary_selection_frozen=False, interpolation_scope="descriptive only",
        interpretation="measurement report only; requirement selection and fresh-seed attainment tests are separate",
        uncertainty_scope="approximate evaluation-stream intervals conditional on each checkpoint and its realized readout fits; fit spread is reported separately; no claim between measured lags")
