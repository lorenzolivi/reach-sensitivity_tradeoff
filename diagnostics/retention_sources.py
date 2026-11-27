"""Read-only spectrum/reach adapters for the exploratory retention bridge.

The ordinary pooled reach archive did not record gate rates. Its best available
long-drive spectra come from independent Lyapunov trajectories of the same
frozen origin. Exact readout-window spectra are available only in the later
nested-budget exchange contract. These conventions are never conflated.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


POOLED_CONTRACT = "pooled_three_history_reach_49152_ridge_1e4"
EXCHANGE_CONTRACT = "frozen_pooled_nested_budget_exchange_calibration"


def _json(path):
    path = Path(path)
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, ensure_ascii=False).encode("utf-8")


def _finite(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and math.isfinite(value)


def _path_within(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"artifact path escapes its archive: {relative}")
    return path


def _check_fingerprints(*values):
    hashes = {str(v) for v in values if v}
    if len(hashes) > 1:
        raise ValueError("retention spectrum and readout have different frozen-model fingerprints")
    return next(iter(hashes), None)


def _verified_arrays(job, filename, array_key, inputs):
    """Verify the compact terminal receipt and the selected NPZ, not large chunks."""
    receipt = job / "terminal.json.gz"
    path = _path_within(job, filename)
    if not receipt.is_file() or not path.is_file():
        return None, {}, "missing_spectrum_or_terminal_receipt"
    inputs.update((receipt, path))
    envelope = _json(receipt)
    state = envelope["state"]
    if hashlib.sha256(_canonical(state)).hexdigest() != envelope["state_sha256"]:
        raise ValueError(f"terminal receipt state hash mismatch: {receipt}")
    expected = state.get("_artifacts", {}).get(filename)
    if not expected or _sha(path) != expected:
        raise ValueError(f"spectrum artifact hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        tau = np.asarray(data[array_key], dtype=float)
        details = {key: int(data[key]) for key in
                   ("window_start", "window_stop", "scored_steps", "warmup_steps") if key in data}
    if tau.ndim != 2 or not all(tau.shape) or not np.isfinite(tau).all() or (tau <= 0).any():
        return None, details, "invalid_full_spectrum"
    details.update(trajectory_count=int(tau.shape[0]), neuron_count=int(tau.shape[1]),
                   spectrum_path=str(path), receipt_path=str(receipt),
                   receipt_result=state.get("result", {}))
    # Equal sizes: flattening is exactly the mean of the per-trajectory mixtures.
    # Trajectories remain repeated observations of one trained seed.
    return tau.ravel(), details, "complete"


def _reset_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        key = next((name for name in ("tau_all", "tau", "taus") if name in data), None)
        if key is None:
            raise ValueError(f"reset spectrum has no tau array: {path}")
        tau = np.asarray(data[key], dtype=float)
        fingerprint = str(data["model_sha256"].item()) if "model_sha256" in data else None
    if not tau.size or not np.isfinite(tau).all() or (tau <= 0).any():
        return None, fingerprint
    return tau.ravel(), fingerprint


def _horizon_fields(precision, fallback=None):
    mean = precision.get("mean_horizon") or fallback or {}
    uncertainty = precision.get("uncertainty_horizon") or {}
    h = precision.get("descriptive_log_tau_interpolation")
    return dict(horizon=float(h) if _finite(h) else math.nan,
                horizon_lower=mean.get("lower"), horizon_upper=mean.get("upper"),
                horizon_censored=mean.get("status") == "right_censored",
                horizon_status=mean.get("status", "unavailable"),
                uncertainty_lower=uncertainty.get("lower"), uncertainty_upper=uncertainty.get("upper"),
                uncertainty_status=uncertainty.get("status", "unavailable"))


def _bank_sources(bundle, exchange_rows, archives, inputs):
    sources = {}
    for name in ("navigation_development", "navigation_fiber"):
        root = Path(archives[name]) if archives.get(name) else None
        path = root / "lyapunov.json.gz" if root else None
        if path is None or not path.is_file():
            continue
        inputs.add(path)
        for row in _json(path):
            key = row["candidate_id"], int(row["seed"])
            if key in sources:
                raise ValueError(f"duplicate long-drive origin spectrum: {key}")
            sources[key] = root, row
    pooled = {}
    if archives.get("navigation_reach"):
        path = Path(archives["navigation_reach"]) / "results.json.gz"
        if path.is_file():
            inputs.add(path)
            pooled = {(r["candidate_id"], int(r["seed"])): r for r in _json(path)}
    exchange = {(r["control_id"], int(r["seed"])): r for r in exchange_rows}
    rows = []
    for network in bundle["networks"]:
        if network["kind"] != "frozen":
            continue
        key = network["control_id"], int(network["seed"])
        record = network.get("record") or {}
        observed = exchange.get(key, {})
        precision = record.get("reach_precision") or {}
        budget = precision.get("total_fit_samples") or record.get("kernel_train_samples_per_fit")
        item = dict(control_id=key[0], seed=key[1], budget=budget,
                    curve_id=f"navigation_bank:{key[0]}:{key[1]}", measurement_set="navigation_bank",
                    source_role="unavailable", spectrum_scope="unavailable", spectrum_path=None,
                    status="missing_spectrum", taus=None,
                    beta_reset=observed.get("beta", record.get("beta_diagnostic")),
                    stability_registered=observed.get("stability_canonical"),
                    reach_contract=record.get("reach_endpoint_contract"),
                    reach_status=record.get("kernel_measurement_status", "unavailable"),
                    **_horizon_fields(precision, record.get("horizon")))
        if item["reach_contract"] not in (None, POOLED_CONTRACT):
            raise ValueError(f"retention bridge requires pooled readouts, found {item['reach_contract']}")
        if _finite(item["horizon"]) and item["reach_contract"] != POOLED_CONTRACT:
            raise ValueError("a measured horizon needs the declared pooled-readout contract before calibration")
        raw_reach = pooled.get(key, {})
        fingerprint = _check_fingerprints(record.get("origin_model_sha256"),
                                         raw_reach.get("model_sha256_before"), raw_reach.get("model_sha256_after"))
        if key in sources:
            root, source = sources[key]
            matched = source.get("matched_spectrum") or {}
            if source.get("status") != "measured" or not matched.get("arrays_file"):
                item["status"] = "unavailable_long_drive_measurement"
            else:
                job = _path_within(root, source["diagnostic_job"])
                tau, details, status = _verified_arrays(job, matched["arrays_file"], "tau_by_trajectory", inputs)
                result = details.pop("receipt_result", {})
                if result and result.get("matched_spectrum") != matched:
                    raise ValueError(f"Lyapunov summary differs from terminal spectrum metadata: {job}")
                fingerprint = _check_fingerprints(fingerprint, source.get("origin_model_sha256"),
                                                 source.get("diagnostic_model_sha256"), source.get("model_sha256"))
                item.update(details, taus=tau, status=status,
                            source_role="origin_lyapunov_late_window",
                            spectrum_scope="same frozen origin, independent long-drive trajectories; not the readout's exact input window")
        else:
            path = Path(network["spectrum"]) if network.get("spectrum") else None
            if path is not None and path.is_file():
                inputs.add(path)
                tau, reset_fingerprint = _reset_arrays(path)
                fingerprint = _check_fingerprints(fingerprint, reset_fingerprint)
                item.update(taus=tau, status="complete" if tau is not None else "invalid_full_spectrum",
                            source_role="reset_spectrum_fallback", spectrum_path=str(path),
                            spectrum_scope="reset-batch spectrum; no long-drive spectrum available")
        if not isinstance(budget, int) or budget <= 0:
            item["status"] = "unavailable_sample_budget"
        item["model_sha256"] = fingerprint
        rows.append(item)
    return rows


def _verify_saved_analysis(root, inputs):
    """Require saved analysis to be tied to the raw results by its source manifest."""
    path = root / "navigation_exchange_figure_sources.json.gz"
    if not path.is_file():
        raise ValueError("nested-budget archive needs its saved analysis source manifest; run its analysis first")
    inputs.add(path)
    manifest = _json(path)
    if manifest.get("contract") != EXCHANGE_CONTRACT:
        raise ValueError("unexpected nested-budget analysis contract")
    expected = {}
    for section in ("sources", "artifacts"):
        for old_path, digest in manifest.get(section, {}).items():
            name = Path(old_path).name
            if name in ("results.json.gz", "plan.json.gz", "navigation_exchange_analysis.json.gz"):
                if name in expected and expected[name] != digest:
                    raise ValueError("ambiguous saved analysis source hashes")
                expected[name] = digest
    for name in ("results.json.gz", "plan.json.gz", "navigation_exchange_analysis.json.gz"):
        path = root / name
        if name not in expected or not path.is_file() or _sha(path) != expected[name]:
            raise ValueError(f"nested-budget saved analysis input hash mismatch: {name}")
        inputs.add(path)


def _exchange_sources(root, bundle, archives, inputs):
    root = Path(root)
    plan_path = root / "plan.json.gz"
    if not plan_path.is_file():
        return [], dict(status="unavailable", reason="missing_plan", path=str(root))
    plan = _json(plan_path)
    inputs.add(plan_path)
    if plan.get("contract") != EXCHANGE_CONTRACT:
        raise ValueError("only the current pooled nested-budget exchange contract is supported")
    config_path = Path(archives["navigation_development"]) / "resolved_config.json.gz"
    config = _json(config_path)
    inputs.add(config_path)
    if plan.get("profile") != config.get("profile"):
        raise ValueError("cannot mix smoke and full retention archives")
    _verify_saved_analysis(root, inputs)
    raw = {(r["candidate_id"], int(r["seed"])): r for r in _json(root / "results.json.gz")}
    analysis = _json(root / "navigation_exchange_analysis.json.gz")
    if analysis.get("contract") != EXCHANGE_CONTRACT:
        raise ValueError("nested-budget analysis contract mismatch")
    summaries = {(r["candidate_id"], int(r["seed"])): r for r in analysis["records"]}
    base_records = {(n["control_id"], int(n["seed"])): n.get("record") or {}
                    for n in bundle["networks"] if n["kind"] == "frozen"}
    budget_list = plan["settings"]["readout"]["total_fitting_samples"]
    output = []
    for declared in plan["planned_origins"]:
        key = declared["candidate_id"], int(declared["seed"])
        if key not in base_records:
            raise ValueError(f"nested-budget origin is not in this navigation bank: {key}")
        r, summary = raw.get(key, {}), summaries.get(key, {})
        fingerprint = _check_fingerprints(base_records[key].get("origin_model_sha256"),
                                         r.get("model_sha256_before"), r.get("model_sha256_after"))
        tau, details, status = None, {}, r.get("status", "unavailable_origin")
        if status == "complete":
            if r.get("contract") != EXCHANGE_CONTRACT or r.get("recipe", {}).get("ridge") != .0001:
                raise ValueError("nested-budget origin changed the declared pooled recipe")
            recipe = r["recipe"]
            if (recipe.get("fitting_blocks") != 3 or recipe.get("threshold") != .5 or
                    recipe.get("intercept_penalized") is not False or recipe.get("total_fitting_samples") != budget_list):
                raise ValueError("nested-budget readout is not the pooled three-history instrument")
            job = _path_within(root, f"measurements/{key[0]}_s{key[1]}")
            matched = r.get("matched_spectrum") or {}
            tau, details, status = _verified_arrays(job, matched.get("rates_artifact", "matched_spectrum.npz"), "tau_by_stream", inputs)
            terminal = details.pop("receipt_result", {})
            if terminal:
                _check_fingerprints(fingerprint, terminal.get("model_sha256_before"), terminal.get("model_sha256_after"))
                if terminal.get("matched_spectrum") != matched:
                    raise ValueError("exchange result differs from terminal matched spectrum")
            if summary.get("matched_spectrum") != matched:
                raise ValueError("exchange analysis differs from raw matched spectrum")
        by_budget = {b["total_fitting_samples"]: b for b in summary.get("budgets", [])}
        for n in budget_list:
            b = by_budget.get(n, {})
            precision = b.get("precision") or {}
            item = dict(control_id=key[0], seed=key[1], budget=n,
                        curve_id=f"nested_budget_exchange:{key[0]}:{key[1]}", measurement_set="nested_budget_exchange",
                        source_role="readout_matched_window", spectrum_scope="rates accumulated over exactly the readout's held-out scored inputs",
                        spectrum_path=None, status=status, taus=tau, model_sha256=fingerprint,
                        beta_reset=base_records[key].get("beta_diagnostic"),
                        stability_registered=1/base_records[key]["information_diagnostic"]
                        if _finite(base_records[key].get("information_diagnostic")) and base_records[key]["information_diagnostic"] > 0 else None,
                        reach_contract=EXCHANGE_CONTRACT, reach_status=r.get("status", "unavailable"),
                        **_horizon_fields(precision))
            item.update(details)
            if status == "complete" and not b:
                item["status"] = "missing_budget_analysis"
            output.append(item)
    return output, dict(status="available", profile=plan["profile"], path=str(root),
                        planned_origins=len(plan["planned_origins"]), budgets=budget_list,
                        source_role="readout_matched_window")


def load_retention_sources(navigation_bundle, exchange_rows, archives, exchange_archive=None):
    """Return all planned network-budget records, arrays, and source provenance.

    ``status`` concerns spectrum availability. Reach censoring and spectral-fit
    resolution stay separate. The caller must keep ``measurement_set`` groups
    separate when fitting a common bridge, and use whole training seeds as units.
    """
    inputs = set()
    rows = _bank_sources(navigation_bundle, exchange_rows, archives, inputs)
    optional = dict(status="not_requested", reason="no current-pooled nested-budget archive supplied")
    if exchange_archive is not None:
        extra, optional = _exchange_sources(Path(exchange_archive), navigation_bundle, archives, inputs)
        rows.extend(extra)
    return dict(records=rows, inputs=sorted(inputs), metadata=dict(
        source_roles=dict(Counter(r["source_role"] for r in rows)),
        statuses=dict(Counter(r["status"] for r in rows)), nested_budget_archive=optional,
        spectrum_pooling="equal-weight trajectory-by-neuron mixture; trajectories are not independent training replicates",
        window_convention="all positive finite time scales retained for the retention proxy, including those outside the Fisher window",
        fallback_convention="reset spectra explicitly tagged; never described as long-drive or readout-matched"))
