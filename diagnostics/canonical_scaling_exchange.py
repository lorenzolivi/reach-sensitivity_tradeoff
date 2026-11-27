"""Preliminary canonical-scaling and exchange-rate checks on saved archives; no torch required.

Exploratory companion to the registered analysis stages (``plot_all.sh``). It
re-reads the raw spectra of the decoupling (Experiment 1), acquisition and
maintenance (Experiment 2) and navigation (Experiment 3) archives, recomputes
the tail quantities on the shared fixed window with the library estimators, and
asks two questions the registered pipeline does not:

1. Canonical scaling. Does the empirical tail spread V (variance of log tau on
   the window) scale with the fitted exponent as the canonical family predicts,
   and how much of an apparent exponent comes from family misfit changing along
   the path? Per network: beta, V, I_c(beta), 1/beta^2, V/I_c and the
   Kolmogorov-Smirnov distance; per iso-drift section: paired whole-seed log-log
   slopes of V, of I_c(beta) and of their ratio against beta, with adjacent
   secants, on all controls and on the family-adequate controls only.
2. Exchange rate. Along the navigation front, how does the log reach horizon
   trade against spectral stability, compared with the -1/gamma law of the
   reach-stability front and with the absolute reach law log H = A/beta? Per
   network: the descriptive horizon and its brackets from the pooled reach
   records; per front pair: paired secants of log log H against log S with a
   whole-seed bootstrap and bracket arithmetic, the law-implied secant on the
   same stability axis, and the constant references -1/2 and -1/3.
3. Experimental measurement model. Does an equal-weight retention mixture of
   the full archived spectrum predict the observed probe horizon and exchange?
   Calibrate one constant across controls and budgets, predict with the entire
   seed held out, and compare full-spectrum, windowed, and canonical mixtures.
   Existing experimental CCDFs provide the spectral-shape evidence; this adds
   a spectrum-to-readout check, not another CCDF plot.
4. Local effective exchange. Characterize every adjacent navigation control
   interval in both directions, with paired seed and evaluation-stream
   resampling. Preserve censored horizon bounds, distinguish mean-increment
   exchange from typical-network costs, and compare each local interval with
   its finite-window reference rather than fitting a universal exponent.

Writes tables, figures and a report to its own output directory. It never
writes into an archive, registers no provenance transition and gates nothing.
Everything here is descriptive; interpretation is settled separately.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from rstlib.core.forced_spectrum import truncated_pareto_beta_mle
from rstlib.core.io_utils import write_csv, write_json
from rstlib.core.measurement import truncated_pareto_fisher
from diagnostics import (retention_analysis, navigation_information_check,
                         navigation_local_exchange, navigation_local_exchange_report)
from diagnostics.retention_sources import load_retention_sources


REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVES = dict(
    decoupling="results/exp1_decoupling_full",
    maintenance="results/exp2_acquisition_maintenance_full/rnn",
    navigation_development="results/exp3_navigation_development_full/rnn",
    navigation_reach="results/exp3_navigation_reach_full/rnn",
    navigation_fiber="results/exp3_navigation_fiber_full/rnn",
    navigation_exchange="results/exp3_navigation_exchange_full/rnn",
)
LABELS = dict(decoupling="Experiment 1", maintenance="Experiment 2", navigation="Experiment 3")
PRIMARY_KIND = dict(decoupling="center_primary_time", maintenance="origin_late_window", navigation="frozen")
REFERENCE_EXCHANGE = {"gamma_2": -0.5, "gamma_3": -1.0 / 3.0}
BOUNDARY_COVERAGE = [
    dict(quantity="scalar tail information", unbounded_gamma_2="beta^-2 diverges",
         modeled_gamma_above_2="beta^-gamma diverges (stipulated model)",
         reference_assumptions="unbounded support; canonical family for gamma=2, stipulated scaling for gamma>2",
         available="fixed-window fitted I_c, empirical log-time variance V, shape discrepancy and local gamma_c",
         unavailable="independent unbounded-support Fisher exponent; true stationary-family score covariance"),
    dict(quantity="scalar-channel pullback eigenvalue", unbounded_gamma_2="Theta(1) if G_omega=Theta(beta)",
         modeled_gamma_above_2="beta^(2-gamma) diverges under the same original-coordinate response condition",
         reference_assumptions="unbounded support; regular broadening with drift bounded above and away from zero",
         available="finite-horizon response in the declared log chart; I_c*g_z^2 and separately V*g_z^2",
         unavailable="the full original-coordinate G_omega and its asymptotic p=1 hypothesis; independent Fisher matrix"),
    dict(quantity="full Fisher determinant", unbounded_gamma_2="Theta(1) additionally under H1,H3,H4",
         modeled_gamma_above_2="beta^(2-gamma) diverges additionally under H1,H3,H4",
         reference_assumptions="unbounded support; regular broadening with drift bounded above and away from zero; H1,H3,H4 along that sequence",
         available="no full-matrix measurement in these archives",
         unavailable="transverse score blocks, Schur complement, full determinant and hypotheses H3-H4"),
]
SCOPE = (
    "Exploratory re-analysis of saved spectra and pooled reach records. Canonical scaling compares the "
    "empirical window variance of log tau with the finite-window canonical information at the fitted "
    "exponent; the two coincide only inside the canonical family, so slopes are reported next to the "
    "family-fit distance. Exchange secants use descriptive horizons of frozen networks; right-censored "
    "horizons (mean score curve above threshold at the largest lag) enter only as lower bounds. "
    "A full-spectrum retention model provides an additional experimental reference, with one common "
    "calibration constant and whole-seed held-out predictions. Local navigation contrasts include paired "
    "seed and test-stream uncertainty with explicit censoring and distinct mean/median estimands. "
    "No selection, gate, or provenance transition is performed."
)


# ----------------------------------------------------------------------------- helpers
def _json(path: Path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    return json.loads(Path(path).read_text())


def _csv(path: Path) -> list[dict]:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt") as handle:
            text = handle.read()
    else:
        text = Path(path).read_text()
    return list(csv.DictReader(io.StringIO(text)))


def _float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _truthy(value) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean(values) -> float:
    values = [v for v in values if _finite(v)]
    return float(np.mean(values)) if values else math.nan


def _loglog(horizon: float) -> float:
    return math.log(math.log(horizon))


def local_gamma_c(beta: float, log_width: float) -> float:
    """Canonical fixed-window elasticity -d log I_c / d log beta.

    This evaluates the fitted family, not an empirical Fisher measurement.
    A series avoids cancellation at small x=beta*c; the limits are 0 and 2.
    """
    if not all(_finite(v) and v > 0 for v in (beta, log_width)):
        return math.nan
    x = beta * log_width
    if x < .1:
        x2 = x * x
        f = 1/12 - x2/240 + x2*x2/6048 - x2**3/172800 + x2**4/5322240
        numerator = x2/120 - x2*x2/1512 + x2**3/28800 - x2**4/665280
    else:
        q = math.exp(-x)
        denominator = -math.expm1(-x)
        f = 1/x**2 - q/denominator**2
        numerator = 2/x**2 - x*q*(1+q)/denominator**3
    return float(numerator / f)


# ----------------------------------------------------------------------------- tail quantities
def tail_quantities(tau, tau_min: float, tau_max: float, *, ks_tolerance: float,
                    beta_floor: float, beta_upper: float) -> dict:
    """Window tail quantities of one spectrum, with the library estimators.

    y = log(tau/tau_min) on the open window; beta by truncated-exponential
    maximum likelihood (mean matching); V = Var(y) with divisor n; I_c(beta) the
    finite-window canonical information; KS between the window sample and the
    fitted canonical law. Nothing is removed or clipped: observations outside
    the window are counted and excluded, as in the registered measurement.
    """
    t = np.asarray(tau, dtype=float).ravel()
    finite = np.isfinite(t) & (t > 0)
    inside = finite & (t > tau_min) & (t < tau_max)
    x = t[inside]
    c = math.log(tau_max / tau_min)
    base = dict(n_observations=int(t.size), n_window=int(x.size),
                window_mass=float(inside.mean()) if t.size else math.nan,
                invalid_fraction=float(1.0 - finite.mean()) if t.size else math.nan,
                below_window_fraction=float(np.mean(finite & (t <= tau_min))) if t.size else math.nan,
                above_window_fraction=float(np.mean(finite & (t >= tau_max))) if t.size else math.nan,
                log_width=c, beta=math.nan, mean_log_tau=math.nan, variance=math.nan,
                information=math.nan, inverse_square=math.nan, ratio=math.nan,
                truncation_ratio=math.nan, beta_times_width=math.nan, local_gamma_c=math.nan,
                ks=math.nan, flagged=None, resolved=False, failure="")
    if x.size < 2:
        return {**base, "failure": "insufficient_window_sample"}
    y = np.log(x / tau_min)
    beta = float(truncated_pareto_beta_mle(x.tolist(), tau_min, tau_max))
    variance = float(np.var(y))
    base.update(beta=beta, beta_times_width=beta*c, mean_log_tau=float(y.mean()), variance=variance)
    if not (np.isfinite(beta) and beta_floor < beta < beta_upper):
        return {**base, "failure": "beta_unresolved"}
    information = float(truncated_pareto_fisher(beta, tau_min, tau_max))
    ys = np.sort(y)
    n = ys.size
    cdf = -np.expm1(-beta * ys) / -math.expm1(-beta * c)
    ks = float(max(np.max(np.arange(1, n + 1) / n - cdf), np.max(cdf - np.arange(n) / n)))
    base.update(information=information, inverse_square=1.0 / beta**2, ratio=variance / information,
                truncation_ratio=information * beta**2, local_gamma_c=local_gamma_c(beta, c),
                ks=ks, flagged=bool(ks > ks_tolerance), resolved=True)
    return base


# ----------------------------------------------------------------------------- statistics
def ols_slope(x, y) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0:
        return math.nan
    dx, dy = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    return float((dx @ dy) / (dx @ dx))


def unit_bootstrap(units, statistic, replicates: int, rng, *, level: float = 0.95) -> dict:
    """Percentile interval of ``statistic(selected_units)`` under whole-unit resampling.

    A unit is a seed (or an experiment-seed pair); every point of a selected unit
    enters with the unit's multiplicity, so paired structure across controls is
    preserved. Replicates whose statistic is undefined are dropped and counted.
    """
    units = list(units)
    point = statistic(units) if units else math.nan
    if len(units) < 2:
        return dict(estimate=point, lower=math.nan, upper=math.nan, n_units=len(units), undefined_replicates=None)
    values, undefined = [], 0
    for _ in range(replicates):
        picks = rng.integers(0, len(units), len(units))
        value = statistic([units[i] for i in picks])
        if _finite(value):
            values.append(value)
        else:
            undefined += 1
    if len(values) < replicates // 2:
        return dict(estimate=point, lower=math.nan, upper=math.nan, n_units=len(units), undefined_replicates=undefined)
    tail = 100.0 * (1.0 - level) / 2.0
    return dict(estimate=point, lower=float(np.percentile(values, tail)), upper=float(np.percentile(values, 100.0 - tail)),
                n_units=len(units), undefined_replicates=undefined)


def joint_unit_bootstrap(units, statistic, replicates: int, rng, *, level: float = .95, resamples=None) -> dict:
    """Evaluate a dictionary-valued statistic on identical whole-seed draws.

    Marginal intervals and the joint covariance retain the coupled estimates.
    Undefined ratios are counted, with no scientific acceptance threshold.
    """
    units = list(units)
    point = statistic(units)
    fields = list(point)
    draws = []
    if len(units) >= 2:
        for iteration in range(replicates):
            picks = (rng.integers(0, len(units), len(units)) if resamples is None else resamples[iteration])
            result = statistic([units[i] for i in picks])
            draws.append([result.get(k, math.nan) for k in fields])
    matrix = np.asarray(draws, dtype=float).reshape((-1, len(fields)))
    summaries = {}
    tail = 100 * (1-level)/2
    for j, key in enumerate(fields):
        values = matrix[:, j]
        finite = values[np.isfinite(values)]
        summaries[key] = dict(estimate=point[key],
            lower=float(np.percentile(finite, tail)) if len(finite) >= 2 else math.nan,
            upper=float(np.percentile(finite, 100-tail)) if len(finite) >= 2 else math.nan,
            undefined_replicates=int(len(values)-len(finite)), n_units=len(units))
    joint = matrix[np.isfinite(matrix).all(axis=1)]
    return dict(statistics=summaries, fields=fields,
        covariance=np.cov(joint, rowvar=False).tolist() if len(joint) >= 2 else None,
        joint_finite_replicates=len(joint), n_units=len(units),
        max_identity_error={k: float(np.max(np.abs(matrix[np.isfinite(matrix[:, j]), j])))
                            if np.isfinite(matrix[:, j]).any() else math.nan
                            for j, k in enumerate(fields) if k.endswith("identity_error")})


def _flatten_joint(item, joint, names=None):
    for key, value in joint["statistics"].items():
        field = (names or {}).get(key, key)
        item[field], item[field+"_lower"], item[field+"_upper"] = value["estimate"], value["lower"], value["upper"]
        item[field+"_undefined_replicates"] = value["undefined_replicates"]
    item["joint_finite_replicates"] = joint["joint_finite_replicates"]
    item["joint_bootstrap_fields"] = joint["fields"]
    item["joint_bootstrap_covariance"] = joint["covariance"]
    item["joint_bootstrap_identity_error"] = joint["max_identity_error"]


def slope_decomposition(points, units):
    slopes = {name: _point_slope(points, "log_"+name)(units)
              for name in ("variance", "information", "ratio")}
    return {**{"slope_"+k: v for k, v in slopes.items()},
        "gamma_variance_proxy": -slopes["variance"], "gamma_c_section": -slopes["information"],
        "variance_identity_error": slopes["variance"]-slopes["information"]-slopes["ratio"]}


def pair_secant(h_narrow: float, h_broad: float, s_narrow: float, s_broad: float) -> float:
    """Secant of log log H against log S between a narrow and a broad control."""
    if not all(_finite(v) and v > 1.0 for v in (h_narrow, h_broad)) or not all(_finite(v) and v > 0 for v in (s_narrow, s_broad)):
        return math.nan
    ds = math.log(s_broad) - math.log(s_narrow)
    if ds == 0:
        return math.nan
    return (_loglog(h_broad) - _loglog(h_narrow)) / ds


# ----------------------------------------------------------------------------- loaders
def _spectrum(path: Path):
    with np.load(path) as arrays:
        return np.asarray(arrays["tau_all"], dtype=float)


def full_spectrum_q99(tau):
    """Descriptive full-population quantile; invalid modes are not trimmed."""
    values = np.asarray(tau, dtype=float).ravel()
    return (float(np.quantile(values, .99)) if values.size and np.isfinite(values).all()
            and (values > 0).all() else math.nan)


def _network(experiment, section, kappa, eta, control_id, seed, seed_index, kind, path, archived=None, **extra):
    return dict(experiment=experiment, label=LABELS[experiment], section=section, kappa=float(kappa),
                eta=float(eta), control_id=control_id, seed=int(seed), seed_index=int(seed_index), kind=kind,
                spectrum=str(path), archived=archived or {}, **extra)


def load_decoupling(root: Path) -> dict:
    """Experiment 1: all-neuron spectra of the unperturbed branch at the primary response time."""
    cfg = _json(root / "resolved_config.json")
    time = int(cfg["primary_response_time"])
    archived = {}
    if (root / "all_neurons" / "windows.csv").is_file():
        for row in _csv(root / "all_neurons" / "windows.csv"):
            archived[(int(row["control_index"]), int(row["replica"]), row["branch"], int(row["elapsed_updates"]))] = row
    networks = []
    for row in _csv(root / "windows.csv"):
        if row["branch"] != "center" or int(row["elapsed_updates"]) != time:
            continue
        index, replica = int(row["control_index"]), int(row["replica"])
        networks.append(_network("decoupling", f"kappa={cfg['kappa_act']:g}", cfg["kappa_act"], row["control"], f"c{index}",
                                 row["seed"], replica + 1, PRIMARY_KIND["decoupling"], root / row["spectrum"],
                                 archived.get((index, replica, "center", time)), exclusion=""))
    return dict(window=(float(cfg["tau_min"]), float(cfg["tau_max"])), ks_tolerance=float(cfg["family_ks_tolerance"]),
                beta_floor=float(cfg["beta_resolution_floor"]), beta_upper=float(cfg["beta_fit_upper"]),
                networks=networks, sections={f"kappa={cfg['kappa_act']:g}": [f"c{i}" for i in range(len(cfg["control_values"]))]},
                controls={f"c{i}": dict(kappa=cfg["kappa_act"], eta=v) for i, v in enumerate(cfg["control_values"])},
                observation=f"unperturbed continuation branch, {time} updates after training; all {cfg['hidden_size']} neurons",
                inputs=[root / "resolved_config.json", root / "windows.csv"] +
                       ([root / "all_neurons" / "windows.csv"] if archived else []))


def load_maintenance(root: Path) -> dict:
    """Experiment 2: late training window of each validation origin before any command."""
    cfg = _json(root / "resolved_config.json")
    networks = []
    for row in _csv(root / "validation_origins.csv"):
        if row.get("phase", "validation") != "validation":
            continue
        index, replica = int(row["control_index"]), int(row["replica"])
        path = root / "measurements" / f"validation_c{index}_s{row['seed']}_late.npz"
        exclusion = "" if _truthy(row.get("valid")) else (row.get("failure") or row.get("status") or "unresolved")
        if not path.is_file():
            exclusion = exclusion or "missing_spectrum"
        networks.append(_network("maintenance", f"kappa={cfg['kappa_act']:g}", cfg["kappa_act"], row["control_value"], f"c{index}",
                                 row["seed"], replica + 1, PRIMARY_KIND["maintenance"], path, row, exclusion=exclusion))
    return dict(window=(float(cfg["tau_min"]), float(cfg["tau_max"])), ks_tolerance=float(cfg["family_ks_tolerance"]),
                beta_floor=float(cfg["beta_resolution_floor"]), beta_upper=float(cfg["beta_fit_upper"]),
                networks=networks, sections={f"kappa={cfg['kappa_act']:g}": [f"c{i}" for i in range(len(cfg["control_values"]))]},
                controls={f"c{i}": dict(kappa=cfg["kappa_act"], eta=v) for i, v in enumerate(cfg["control_values"])},
                observation=f"last {cfg['measurement_steps']}-update training window of the validation origins; all {cfg['hidden_size']} neurons",
                inputs=[root / "resolved_config.json", root / "validation_origins.csv"])


def load_navigation(development: Path, reach: Path | None, fiber: Path | None) -> dict:
    """Experiment 3: frozen-network spectra (primary) and training windows of the development bank.

    Records come from the pooled-reach import (fiber archive when present, which
    also carries the added control; otherwise the reach archive). Registered
    front coordinates come from the matching Pareto artifact.
    """
    cfg = _json(development / "resolved_config.json.gz")
    shared, nav = cfg["shared"], cfg["navigation"]
    manifest = _json(development / "network_manifest.json.gz")
    seed_index = {int(seed): i + 1 for i, seed in enumerate(manifest["planned_seeds"])}
    inputs = [development / "resolved_config.json.gz", development / "network_manifest.json.gz"]
    records_path = pareto_path = None
    if fiber is not None and (fiber / "fiber_development_records.json.gz").is_file():
        records_path = fiber / "fiber_development_records.json.gz"
        pareto_path = fiber / "navigation_fiber_analysis.json.gz"
    elif reach is not None and (reach / "development_records_with_reach.json.gz").is_file():
        records_path = reach / "development_records_with_reach.json.gz"
        pareto_path = reach / "navigation_pareto.json.gz"
    if records_path is None:
        raise FileNotFoundError("no pooled-reach navigation records found (fiber or reach archive)")
    records = _json(records_path)
    inputs.append(records_path)
    contracts = sorted({str(r.get("reach_endpoint_contract")) for r in records})
    pareto = {}
    front = []
    if pareto_path is not None and pareto_path.is_file():
        payload = _json(pareto_path)
        payload = payload.get("updated_front", payload)
        pareto = {row["candidate_id"]: row for row in payload.get("rows", [])}
        front = list(payload.get("conservative_front_candidate_ids", []))
        inputs.append(pareto_path)
    training_window = {}
    roots = [development] + ([fiber] if fiber is not None and fiber.is_dir() else [])
    for base in roots:
        path = base / "origin_diagnostics.csv.gz"
        if path.is_file():
            inputs.append(path)
            for row in _csv(path):
                if row.get("measurement_kind") == "training_window":
                    training_window[(row["candidate_id"], int(row["seed"]))] = row
    measurement_dirs = [base / "measurements" for base in roots]

    def locate(name: str) -> Path | None:
        for directory in measurement_dirs:
            if (directory / name).is_file():
                return directory / name
        return None

    networks, controls, sections = [], {}, {}
    for record in records:
        cid, seed = record["candidate_id"], int(record["seed"])
        kappa, eta = float(record["kappa_act"]), float(record["eta_G"])
        section = f"kappa={kappa:g}"
        controls.setdefault(cid, dict(kappa=kappa, eta=eta))
        sections.setdefault(section, [])
        if cid not in sections[section]:
            sections[section].append(cid)
        exclusion = "" if (record.get("status") == "complete" and record.get("numerical_resolved")) else (record.get("numerical_failure") or record.get("status") or "unresolved")
        frozen = locate(f"{cid}_s{seed}_frozen.npz")
        late = locate(f"{cid}_s{seed}_late.npz")
        archived_frozen = dict(beta_hat=record.get("beta_diagnostic"), empirical_tilt_information=record.get("empirical_information"),
                               fitted_fisher_information=record.get("information_diagnostic"), family_ks=record.get("family_ks"))
        networks.append(_network("navigation", section, kappa, eta, cid, seed, seed_index.get(seed, 0), "frozen",
                                 frozen or "", archived_frozen, exclusion=exclusion if frozen else (exclusion or "missing_spectrum"),
                                 record=record, registered=pareto.get(cid)))
        networks.append(_network("navigation", section, kappa, eta, cid, seed, seed_index.get(seed, 0), "training_window",
                                 late or "", training_window.get((cid, seed)), exclusion=exclusion if late else (exclusion or "missing_spectrum")))
    for section in sections:
        sections[section].sort(key=lambda c: controls[c]["eta"])
    return dict(window=(float(shared["tau_min"]), float(shared["tau_max"])), ks_tolerance=float(shared["family_ks_tolerance"]),
                beta_floor=float(shared["beta_resolution_floor"]), beta_upper=float(shared["beta_fit_upper"]),
                networks=networks, sections=sections, controls=controls, front=front, pareto=pareto,
                reach_contracts=contracts, records_path=str(records_path), planned_seeds=[int(s) for s in manifest["planned_seeds"]],
                observation=f"frozen weights on independent input batches (primary) and the last training window; all {shared['hidden_size']} neurons",
                inputs=inputs)


# ----------------------------------------------------------------------------- canonical scaling
ARCHIVE_FIELDS = (("beta", "beta_hat"), ("variance", "empirical_tilt_information"),
                  ("information", "fitted_fisher_information"), ("ks", "family_ks"))


def measure_networks(bundle: dict) -> list[dict]:
    """Recompute the window quantities for every network of one archive and compare with the archive."""
    tau_min, tau_max = bundle["window"]
    rows = []
    for network in bundle["networks"]:
        row = {k: v for k, v in network.items() if k not in ("archived", "record", "registered")}
        if network["exclusion"]:
            row.update(resolved=False, failure=network["exclusion"], archive_max_discrepancy=math.nan)
            rows.append(row)
            continue
        tau = _spectrum(Path(network["spectrum"]))
        row["tau_q99_full"] = full_spectrum_q99(tau)
        quantities = tail_quantities(tau, tau_min, tau_max, ks_tolerance=bundle["ks_tolerance"],
                                     beta_floor=bundle["beta_floor"], beta_upper=bundle["beta_upper"])
        row.update(quantities)
        discrepancies = []
        for mine, theirs in ARCHIVE_FIELDS:
            reference = _float((network.get("archived") or {}).get(theirs))
            if _finite(reference) and _finite(row.get(mine)):
                discrepancies.append(abs(row[mine] - reference))
        row["archive_max_discrepancy"] = max(discrepancies) if discrepancies else math.nan
        rows.append(row)
    return rows


def _point_slope(points: list[dict], field: str):
    """OLS slope of ``field`` against log beta over the points of the selected units (with multiplicity)."""
    by_unit: dict = {}
    for p in points:
        by_unit.setdefault(p["unit"], ([], []))
        by_unit[p["unit"]][0].append(p["log_beta"])
        by_unit[p["unit"]][1].append(p[field])

    def statistic(units):
        x, y = [], []
        for unit in units:
            if unit in by_unit:
                x.extend(by_unit[unit][0])
                y.extend(by_unit[unit][1])
        return ols_slope(x, y)
    return statistic


def section_slopes(rows: list[dict], sections: dict, controls: dict, experiment: str, kind: str, *,
                   front: list, replicates: int, rng, ks_tolerance: float, group_index: dict) -> list[dict]:
    """Paired whole-seed log-log slopes along each iso-drift section, on three control subsets."""
    out = []
    for section, control_ids in sections.items():
        section_rows = [r for r in rows if r["experiment"] == experiment and r["kind"] == kind and r["section"] == section and r["resolved"]]
        adequate = [c for c in control_ids if group_index.get((experiment, kind, section, c), {}).get("family_adequate")]
        subsets = {"all": list(control_ids), "family_adequate": adequate}
        if front:
            front_ids = [c for c in control_ids if c in front]
            if len(front_ids) >= 2:
                subsets["registered_front"] = front_ids
        for subset, ids in subsets.items():
            points = [dict(unit=r["seed"], control_id=r["control_id"], log_beta=math.log(r["beta"]),
                           log_variance=math.log(r["variance"]), log_information=math.log(r["information"]),
                           log_ratio=math.log(r["ratio"])) for r in section_rows if r["control_id"] in ids]
            units = sorted({p["unit"] for p in points})
            if len(ids) < 2 or len(points) < 3:
                out.append(dict(experiment=experiment, label=LABELS[experiment], kind=kind, section=section, subset=subset,
                                controls=" ".join(ids), n_controls=len(ids), n_points=len(points), n_seeds=len(units), status="insufficient"))
                continue
            betas = [p["log_beta"] for p in points]
            item = dict(experiment=experiment, label=LABELS[experiment], kind=kind, section=section, subset=subset,
                        controls=" ".join(ids), n_controls=len(ids), n_points=len(points), n_seeds=len(units), status="ok",
                        beta_min=math.exp(min(betas)), beta_max=math.exp(max(betas)),
                        mean_ks=_mean([r["ks"] for r in section_rows if r["control_id"] in ids]),
                        flagged_fraction=_mean([float(r["flagged"]) for r in section_rows if r["control_id"] in ids]))
            _flatten_joint(item, joint_unit_bootstrap(units,
                lambda picked: slope_decomposition(points, picked), replicates, rng))
            # Adjacent-control secants of log V against log beta: paired differences are
            # averaged over seeds before the ratio is taken, so a seed whose exponent
            # barely moves cannot dominate through a vanishing denominator.
            secants = []
            ordered = [c for c in ids]
            for narrow, broad in zip(ordered, ordered[1:]):
                by_seed = {}
                for p in points:
                    if p["control_id"] in (narrow, broad):
                        by_seed.setdefault(p["unit"], {})[p["control_id"]] = p
                pairs = {s: v for s, v in by_seed.items() if len(v) == 2}

                def statistic(units, pairs=pairs, narrow=narrow, broad=broad):
                    picked = [u for u in units if u in pairs]
                    if not picked:
                        return math.nan
                    d_beta = float(np.mean([pairs[u][broad]["log_beta"] - pairs[u][narrow]["log_beta"] for u in picked]))
                    d_var = float(np.mean([pairs[u][broad]["log_variance"] - pairs[u][narrow]["log_variance"] for u in picked]))
                    return d_var / d_beta if d_beta != 0 else math.nan
                boot = unit_bootstrap(sorted(pairs), statistic, replicates, rng)
                secants.append(dict(experiment=experiment, label=LABELS[experiment], kind=kind, section=section, subset=subset,
                                    narrow_control=narrow, broad_control=broad, n_pairs=len(pairs),
                                    secant_variance=boot["estimate"], secant_variance_lower=boot["lower"], secant_variance_upper=boot["upper"]))
            item["adjacent_secants"] = secants
            out.append(item)
    return out


def group_summaries(rows: list[dict], *, replicates: int, rng, ks_tolerance: float) -> list[dict]:
    """Per-control means with whole-seed bootstrap intervals and family-adequacy flags."""
    eta_of = {(r["experiment"], r["kind"], r["section"], r["control_id"]): r["eta"] for r in rows}
    keys = sorted(eta_of, key=lambda k: (k[0], k[1], k[2], eta_of[k], k[3]))
    out = []
    for key in keys:
        members = [r for r in rows if (r["experiment"], r["kind"], r["section"], r["control_id"]) == key]
        resolved = [r for r in members if r["resolved"]]
        item = dict(experiment=key[0], label=LABELS[key[0]], kind=key[1], section=key[2], control_id=key[3],
                    kappa=members[0]["kappa"], eta=members[0]["eta"], n_planned=len(members), n_resolved=len(resolved),
                    exclusions="; ".join(sorted({f"i={r['seed_index']}: {r['failure']}" for r in members if not r["resolved"]})))
        if not resolved:
            out.append(item)
            continue
        units = sorted({r["seed"] for r in resolved})
        for field in ("beta", "variance", "information", "inverse_square", "ratio", "truncation_ratio",
                      "beta_times_width", "local_gamma_c", "ks", "window_mass"):
            values = {r["seed"]: r[field] for r in resolved}
            boot = unit_bootstrap(units, lambda picked, values=values: float(np.mean([values[u] for u in picked])), replicates, rng)
            item[f"mean_{field}"] = boot["estimate"]
            item[f"mean_{field}_lower"] = boot["lower"]
            item[f"mean_{field}_upper"] = boot["upper"]
        item["flagged_fraction"] = _mean([float(r["flagged"]) for r in resolved])
        item["family_adequate"] = bool(item["mean_ks"] <= ks_tolerance and item["flagged_fraction"] <= 0.5)
        item["archive_max_discrepancy"] = max([r["archive_max_discrepancy"] for r in resolved if _finite(r["archive_max_discrepancy"])] or [math.nan])
        out.append(item)
    return out


# ----------------------------------------------------------------------------- exchange
def exchange_networks(rows: list[dict], bundle: dict) -> list[dict]:
    """Per frozen navigation network: horizons, brackets, both stability axes and the reach-law constant."""
    out = []
    index = {(n["control_id"], n["seed"]): n for n in bundle["networks"] if n["kind"] == "frozen"}
    for row in rows:
        if row["experiment"] != "navigation" or row["kind"] != "frozen":
            continue
        record = index[(row["control_id"], row["seed"])].get("record") or {}
        precision = record.get("reach_precision") or {}
        mean_horizon = precision.get("mean_horizon") or record.get("horizon") or {}
        uncertainty = precision.get("uncertainty_horizon") or {}
        grid = precision.get("taus") or []
        horizon = precision.get("descriptive_log_tau_interpolation")
        censored = mean_horizon.get("status") == "right_censored"
        point_resolved = _finite(horizon) and horizon > 1 and not censored
        item = dict({k: row[k] for k in ("experiment", "label", "section", "kappa", "eta", "control_id", "seed", "seed_index", "resolved")},
                    reach_contract=record.get("reach_endpoint_contract"), grid_max=max(grid) if grid else None,
                    threshold=precision.get("threshold"), n_test_streams=precision.get("n_test_streams"),
                    total_fit_samples=precision.get("total_fit_samples"),
                    horizon=horizon if _finite(horizon) else math.nan, horizon_censored=bool(censored),
                    horizon_point_resolved=bool(point_resolved),
                    horizon_lower=mean_horizon.get("lower"), horizon_upper=mean_horizon.get("upper"),
                    horizon_status=mean_horizon.get("status"),
                    uncertainty_lower=uncertainty.get("lower"), uncertainty_upper=uncertainty.get("upper"),
                    uncertainty_status=uncertainty.get("status"),
                    beta=row.get("beta", math.nan), tau_q99_full=row.get("tau_q99_full", math.nan),
                    variance=row.get("variance", math.nan), information=row.get("information", math.nan),
                    ks=row.get("ks", math.nan), flagged=row.get("flagged"))
        if row["resolved"]:
            item.update(stability_canonical=1.0 / row["information"], stability_empirical=1.0 / row["variance"],
                        inverse_beta=1.0 / row["beta"],
                        log_horizon=math.log(horizon) if point_resolved else math.nan,
                        reach_constant=row["beta"] * math.log(horizon) if point_resolved else math.nan,
                        log_horizon_lower_bound=math.log(mean_horizon["lower"]) if _finite(mean_horizon.get("lower")) else math.nan)
        out.append(item)
    return out


def exchange_groups(networks: list[dict], bundle: dict, *, replicates: int, rng) -> list[dict]:
    """Per control: censoring, geometric-mean horizon, mean stabilities, registered front coordinates."""
    out = []
    for cid in sorted({n["control_id"] for n in networks}, key=lambda c: (bundle["controls"][c]["kappa"], bundle["controls"][c]["eta"])):
        members = [n for n in networks if n["control_id"] == cid]
        resolved = [n for n in members if n["resolved"]]
        usable = [n for n in resolved if n["horizon_point_resolved"]]
        registered = bundle["pareto"].get(cid) or {}
        item = dict(experiment="navigation", label=LABELS["navigation"], section=members[0]["section"], control_id=cid,
                    kappa=members[0]["kappa"], eta=members[0]["eta"], n_planned=len(members), n_resolved=len(resolved),
                    n_uncensored=len(usable), on_registered_front=cid in bundle["front"],
                    registered_reach_lower=(registered.get("reach") or {}).get("lower"),
                    registered_reach_upper=(registered.get("reach") or {}).get("upper"),
                    registered_stability_mean=(registered.get("stability_mean_interval") or [None])[0],
                    registered_stability_lower=(registered.get("stability_mean_confidence_interval") or [None, None])[0],
                    registered_stability_upper=(registered.get("stability_mean_confidence_interval") or [None, None])[1],
                    registered_qualified=registered.get("qualified"))
        quantiles = [n["tau_q99_full"] for n in members if _finite(n.get("tau_q99_full")) and n["tau_q99_full"] > 0]
        item.update(n_tau_q99_full=len(quantiles),
                    geometric_tau_q99_full=math.exp(_mean([math.log(q) for q in quantiles])) if quantiles else math.nan)
        if resolved:
            units = sorted({n["seed"] for n in resolved})
            for field in ("beta", "stability_canonical", "stability_empirical", "information", "variance", "ks"):
                values = {n["seed"]: n[field] for n in resolved}
                boot = unit_bootstrap(units, lambda picked, values=values: float(np.mean([values[u] for u in picked])), replicates, rng)
                item[f"mean_{field}"] = boot["estimate"]
                item[f"mean_{field}_lower"] = boot["lower"]
                item[f"mean_{field}_upper"] = boot["upper"]
            item["mean_log_beta"] = _mean([math.log(n["beta"]) for n in resolved])
            item["mean_log_stability_canonical"] = _mean([math.log(n["stability_canonical"]) for n in resolved])
            item["mean_log_stability_empirical"] = _mean([math.log(n["stability_empirical"]) for n in resolved])
            item["flagged_fraction"] = _mean([float(n["flagged"]) for n in resolved])
        if usable:
            units = sorted({n["seed"] for n in usable})
            logs = {n["seed"]: n["log_horizon"] for n in usable}
            boot = unit_bootstrap(units, lambda picked, logs=logs: float(np.mean([logs[u] for u in picked])), replicates, rng)
            item.update(geometric_mean_horizon=math.exp(boot["estimate"]),
                        geometric_mean_horizon_lower=math.exp(boot["lower"]) if _finite(boot["lower"]) else math.nan,
                        geometric_mean_horizon_upper=math.exp(boot["upper"]) if _finite(boot["upper"]) else math.nan,
                        mean_log_horizon=boot["estimate"])
            constants = {n["seed"]: n["reach_constant"] for n in usable}
            boot = unit_bootstrap(units, lambda picked, constants=constants: float(np.mean([constants[u] for u in picked])), replicates, rng)
            item.update(mean_reach_constant=boot["estimate"], mean_reach_constant_lower=boot["lower"], mean_reach_constant_upper=boot["upper"])
        if resolved:
            # Geometric mean over all resolved seeds with censored horizons entered at their
            # lower bound: a lower bound on the control's geometric-mean horizon.
            at_bound = [n["log_horizon"] if n["horizon_point_resolved"] else n["log_horizon_lower_bound"] for n in resolved]
            item["n_censored"] = sum(n["horizon_censored"] for n in resolved)
            item["n_uninterpolated"] = sum(not n["horizon_point_resolved"] and not n["horizon_censored"] for n in resolved)
            item["geometric_mean_horizon_at_bound"] = math.exp(_mean(at_bound)) if all(_finite(v) for v in at_bound) else math.nan
        out.append(item)
    return out


def exchange_components(delta_log_beta, delta_loglog_horizon, delta_log_stability):
    """Same-pair decomposition E=-r_H/gamma_axis, with explicit legacy aliases.

    Each delta is averaged over the same seed pairs before any ratio is taken.
    The axis elasticity is information elasticity only for S=1/I_c; for S=1/V
    it is an empirical-variance elasticity, named separately by the caller.
    """
    db, dh, ds = (float(np.mean(v)) if len(v) else math.nan
                  for v in (delta_log_beta, delta_loglog_horizon, delta_log_stability))
    reach = -dh/db if _finite(db) and db != 0 else math.nan
    gamma = ds/db if _finite(db) and db != 0 else math.nan
    exchange = dh/ds if _finite(ds) and ds != 0 else math.nan
    reference = -db/ds if _finite(ds) and ds != 0 else math.nan
    decomposed = -reach/gamma if _finite(gamma) and gamma != 0 else math.nan
    return dict(reach_elasticity_secant=reach, stability_elasticity_secant=gamma,
                measured_exchange=exchange, decomposed_exchange=decomposed,
                reach_elasticity_minus_one=reach-1,
                # Compatibility aliases for existing diagnostic consumers.
                measured_reach_exponent=reach, effective_stability_exponent=gamma,
                paired_secant=exchange, law_secant=reference, a_minus_one=reach-1,
                exchange_minus_same_axis_reference=exchange-reference,
                exchange_minus_gamma_2=exchange+.5, exchange_minus_gamma_3=exchange+1/3,
                exchange_identity_error=exchange-decomposed,
                delta_log_beta=db, delta_log_stability=ds, delta_loglog_horizon_measured=dh)


def _name_axis_elasticity(item, axis):
    """Keep the fitted information and the measured variance proxy distinct."""
    name = "information_elasticity_secant" if axis == "canonical" else "variance_elasticity_secant"
    item["elasticity_coordinate"] = "fitted_tail_information" if axis == "canonical" else "empirical_log_time_variance_proxy"
    item["elasticity_symbol"] = "gamma_c,sec" if axis == "canonical" else "gamma_V,sec"
    for suffix in ("", "_lower", "_upper", "_undefined_replicates"):
        source = "stability_elasticity_secant"+suffix
        if source in item:
            item[name+suffix] = item[source]


def exchange_seed_components(networks: list[dict], groups: list[dict], bundle: dict) -> list[dict]:
    """Save paired deltas and ratios for every planned front-pair seed.

    These rows are observations, not independent bootstrap intervals. Aggregate
    ratios and their intervals use the joint whole-seed bootstrap in
    exchange_secants; averaging the individual-seed ratios is a different
    estimand. Censored or unavailable horizons never acquire point estimates.
    """
    by_id = {g["control_id"]: g for g in groups}
    front = sorted((c for c in bundle["front"] if c in by_id), key=lambda c: -by_id[c]["mean_beta"])
    lookup = {(r["control_id"], r["seed"]): r for r in networks}
    planned = sorted(set(bundle.get("planned_seeds") or []) | {r["seed"] for r in networks})
    out = []
    for i, narrow in enumerate(front):
        for broad in front[i+1:]:
            for axis, field in (("canonical", "stability_canonical"), ("empirical", "stability_empirical")):
                for seed in planned:
                    n, b = lookup.get((narrow, seed)), lookup.get((broad, seed))
                    present = n is not None and b is not None
                    resolved = present and n.get("resolved", False) and b.get("resolved", False)
                    coordinates = resolved and all(_finite(r.get(key)) and r[key] > 0
                                                   for r in (n, b) for key in ("beta", field))
                    horizons = present and all(r.get("horizon_point_resolved", False)
                                               and _finite(r.get("horizon")) and r["horizon"] > 1 for r in (n, b))
                    usable = bool(coordinates and horizons)
                    censor = ("both" if n.get("horizon_censored") and b.get("horizon_censored") else
                              "narrow" if n.get("horizon_censored") else "broad" if b.get("horizon_censored") else "none") if present else "unavailable"
                    status = ("missing_network" if not present else "unresolved_spectrum" if not resolved else
                              "invalid_coordinates" if not coordinates else "censored_horizon" if censor != "none" else
                              "horizon_point_unavailable" if not horizons else "usable")
                    item = dict(narrow_control=narrow, broad_control=broad, stability_axis=axis, seed=seed,
                                planned=True, narrow_present=n is not None, broad_present=b is not None,
                                usable_for_aggregate=usable, pair_status=status, censor_status=censor)
                    for prefix, row in (("narrow", n), ("broad", b)):
                        for key in ("beta", "tau_q99_full", "horizon", "horizon_lower", "horizon_upper", "horizon_status", "horizon_censored", "resolved"):
                            item[prefix+"_"+key] = row.get(key) if row is not None else None
                        item[prefix+"_stability"] = row.get(field) if row is not None else None
                    item["tau_q99_full_ratio"] = (b["tau_q99_full"]/n["tau_q99_full"] if present
                        and all(_finite(r.get("tau_q99_full")) and r["tau_q99_full"] > 0 for r in (n, b)) else math.nan)
                    db = math.log(b["beta"])-math.log(n["beta"]) if coordinates else math.nan
                    ds = math.log(b[field])-math.log(n[field]) if coordinates else math.nan
                    dh = _loglog(b["horizon"])-_loglog(n["horizon"]) if usable else math.nan
                    item.update(exchange_components([db], [dh], [ds]))
                    _name_axis_elasticity(item, axis)
                    item["per_seed_ratios_resolved"] = all(_finite(item[k]) for k in
                        ("reach_elasticity_secant", "stability_elasticity_secant", "measured_exchange", "decomposed_exchange"))
                    out.append(item)
    return out


def horizon_bracket_secant(narrow_rows, broad_rows, units, field, *, score_uncertainty=False):
    """Interval arithmetic for paired log-log horizons, preserving open upper bounds.

    The bounds use archived intervals as supplied. This is not a new simultaneous
    confidence interval across networks, nor a joint seed-and-stream bootstrap.
    """
    prefix = "uncertainty" if score_uncertainty else "horizon"
    lows, highs, differences = [], [], []
    for unit in units:
        n, b = narrow_rows[unit], broad_rows[unit]
        ln, lb = n.get(prefix+"_lower"), b.get(prefix+"_lower")
        if not all(_finite(v) and v > 1 for v in (ln, lb)):
            return dict(lower=math.nan, upper=math.nan, n_pairs=len(units), status="unavailable_lower_bound")
        un, ub = n.get(prefix+"_upper"), b.get(prefix+"_upper")
        if any(v is not None and (not _finite(v) or v <= 1) for v in (un, ub)):
            return dict(lower=math.nan, upper=math.nan, n_pairs=len(units), status="invalid_upper_bound")
        lows.append(_loglog(lb)-(_loglog(un) if un is not None else math.inf))
        highs.append((_loglog(ub) if ub is not None else math.inf)-_loglog(ln))
        differences.append(math.log(b[field])-math.log(n[field]))
    ds = _mean(differences)
    if not units or not _finite(ds) or ds == 0:
        return dict(lower=math.nan, upper=math.nan, n_pairs=len(units), status="undefined_stability_difference")
    ends = sorted([float(np.mean(lows))/ds, float(np.mean(highs))/ds])
    return dict(lower=ends[0], upper=ends[1], n_pairs=len(units),
                status="bounded" if all(_finite(v) for v in ends) else "open")


def exchange_secants(networks: list[dict], groups: list[dict], bundle: dict, *, replicates: int, rng) -> list[dict]:
    """Paired secants of log log H against log S across front pairs, on both stability axes.

    For each ordered pair (narrower, broader) of registered-front controls:
    the paired secant of the descriptive horizons over uncensored seed pairs
    (paired differences averaged over seeds before the ratio; whole-seed
    bootstrap), the same statistic with censored horizons entered at their lower
    bound, the range implied by the mean-curve brackets, the group-level secant
    from geometric-mean horizons, the registered-coordinate secant (supported
    prefix lower bound against stability mean), and the law-implied secant
    -Delta log beta / Delta log S on the same axis, whose constant-stability
    references are -1/2 (gamma = 2) and -1/3 (gamma = 3).
    """
    by_id = {g["control_id"]: g for g in groups}
    front = [c for c in bundle["front"] if c in by_id]
    front.sort(key=lambda c: -by_id[c]["mean_beta"])
    out = []
    pairs = [(a, b) for i, a in enumerate(front) for b in front[i + 1:]]
    seen = set()
    for pair in pairs:
        narrow, broad = pair[0], pair[1]
        tag = pair[2] if len(pair) > 2 else "front_pair"
        if (narrow, broad, tag) in seen:
            continue
        seen.add((narrow, broad, tag))
        n_rows = {n["seed"]: n for n in networks if n["control_id"] == narrow and n["resolved"]}
        b_rows = {n["seed"]: n for n in networks if n["control_id"] == broad and n["resolved"]}
        common = sorted(set(n_rows) & set(b_rows))
        usable = [s for s in common if n_rows[s]["horizon_point_resolved"] and b_rows[s]["horizon_point_resolved"]]
        resamples = rng.integers(0, len(usable), (replicates, len(usable))) if len(usable) >= 2 else None
        gn, gb = by_id[narrow], by_id[broad]
        for axis, field in (("canonical", "stability_canonical"), ("empirical", "stability_empirical")):
            item = dict(comparison=tag, narrow_control=narrow, broad_control=broad, stability_axis=axis,
                        narrow_mean_beta=gn["mean_beta"], broad_mean_beta=gb["mean_beta"],
                        n_common_seeds=len(common))
            item["n_uncensored_pairs"] = len(usable)
            item["n_censored_narrow"] = sum(1 for s in common if n_rows[s]["horizon_censored"])
            item["n_censored_broad"] = sum(1 for s in common if b_rows[s]["horizon_censored"])
            item["n_uninterpolated_narrow"] = sum(not n_rows[s]["horizon_point_resolved"] and not n_rows[s]["horizon_censored"] for s in common)
            item["n_uninterpolated_broad"] = sum(not b_rows[s]["horizon_point_resolved"] and not b_rows[s]["horizon_censored"] for s in common)

            def _horizon(row, at_bound: bool):
                if row["horizon_point_resolved"]:
                    return row["horizon"]
                return row["horizon_lower"] if at_bound else math.nan

            def statistic(units, at_bound=False):
                # Paired differences averaged over seeds before the ratio is taken.
                d_h, d_s = [], []
                for u in units:
                    hn, hb = _horizon(n_rows[u], at_bound), _horizon(b_rows[u], at_bound)
                    if all(_finite(v) and v > 1.0 for v in (hn, hb)):
                        d_h.append(_loglog(hb) - _loglog(hn))
                        d_s.append(math.log(b_rows[u][field]) - math.log(n_rows[u][field]))
                if not d_h or float(np.mean(d_s)) == 0:
                    return math.nan
                return float(np.mean(d_h)) / float(np.mean(d_s))
            def components(units):
                return exchange_components(
                    [math.log(b_rows[u]["beta"])-math.log(n_rows[u]["beta"]) for u in units],
                    [_loglog(b_rows[u]["horizon"])-_loglog(n_rows[u]["horizon"]) for u in units],
                    [math.log(b_rows[u][field])-math.log(n_rows[u][field]) for u in units])
            _flatten_joint(item, joint_unit_bootstrap(usable, components, replicates, rng, resamples=resamples))
            _name_axis_elasticity(item, axis)
            item["secant_censored_at_bound"] = statistic(common, at_bound=True)
            item["stability_difference_interval_contains_zero"] = (
                item["delta_log_stability_lower"] <= 0 <= item["delta_log_stability_upper"])
            item["beta_difference_interval_contains_zero"] = (
                item["delta_log_beta_lower"] <= 0 <= item["delta_log_beta_upper"])
            item["n_family_flagged_networks_in_pairs"] = sum(bool(row.get("flagged"))
                for u in usable for row in (n_rows[u], b_rows[u]))
            item["n_pairs_with_family_flag"] = sum(bool(n_rows[u].get("flagged") or b_rows[u].get("flagged")) for u in usable)
            item["same_pair_beta_min"] = min((row["beta"] for u in usable for row in (n_rows[u], b_rows[u])), default=math.nan)
            item["same_pair_beta_max"] = max((row["beta"] for u in usable for row in (n_rows[u], b_rows[u])), default=math.nan)
            for name, selected, score in (("mean_curve_all_pairs", common, False),
                                          ("score_uncertainty", common, True)):
                bound = horizon_bracket_secant(n_rows, b_rows, selected, field, score_uncertainty=score)
                item[name+"_secant_lower"], item[name+"_secant_upper"] = bound["lower"], bound["upper"]
                item[name+"_secant_status"] = bound["status"]
            # Bracket arithmetic on the mean-curve brackets of the uncensored pairs: the
            # paired differences of the bracket corners are averaged over seeds, then divided
            # by the averaged stability difference, like the point estimate.
            corners = [(n_rows[u]["horizon_lower"], n_rows[u]["horizon_upper"], b_rows[u]["horizon_lower"], b_rows[u]["horizon_upper"]) for u in usable]
            if usable and all(_finite(v) and v > 1.0 for corner in corners for v in corner):
                d_s = float(np.mean([math.log(b_rows[u][field]) - math.log(n_rows[u][field]) for u in usable]))
                low = float(np.mean([_loglog(lb) - _loglog(un) for (_, un, lb, _) in corners]))
                high = float(np.mean([_loglog(ub) - _loglog(ln) for (ln, _, _, ub) in corners]))
                ends = sorted([low / d_s, high / d_s]) if d_s != 0 else [math.nan, math.nan]
                item.update(bracket_secant_min=ends[0], bracket_secant_max=ends[1])
            else:
                item.update(bracket_secant_min=math.nan, bracket_secant_max=math.nan)
            # Group-level secants.
            log_s_n, log_s_b = gn[f"mean_log_{field}"], gb[f"mean_log_{field}"]
            ds = log_s_b - log_s_n
            geometric = (gb.get("mean_log_horizon"), gn.get("mean_log_horizon"))
            item["geometric_secant"] = ((math.log(geometric[0]) - math.log(geometric[1])) / ds
                                        if all(_finite(v) and v > 0 for v in geometric) and ds != 0 else math.nan)
            stability_registered = (gn.get("registered_stability_mean"), gb.get("registered_stability_mean"))
            reach_registered = (gn.get("registered_reach_lower"), gb.get("registered_reach_lower"))
            if axis == "canonical" and all(_finite(v) for v in stability_registered + reach_registered):
                item["registered_secant"] = pair_secant(reach_registered[0], reach_registered[1], stability_registered[0], stability_registered[1])
            else:
                item["registered_secant"] = math.nan
            # Match the law reference and shortfall to the measured statistic:
            # identical uncensored pairs, and mean paired log differences.
            d_log_beta = _mean([math.log(b_rows[u]["beta"]) - math.log(n_rows[u]["beta"]) for u in usable])
            paired_ds = _mean([math.log(b_rows[u][field]) - math.log(n_rows[u][field]) for u in usable])
            item["law_secant"] = (-d_log_beta / paired_ds) if _finite(paired_ds) and paired_ds != 0 else math.nan
            item["delta_log_stability"] = paired_ds
            item["delta_log_beta"] = d_log_beta
            item["delta_loglog_horizon_measured"] = _mean([
                _loglog(b_rows[u]["horizon"]) - _loglog(n_rows[u]["horizon"]) for u in usable])
            item["delta_loglog_horizon_law"] = -d_log_beta
            item["shortfall_ratio"] = (item["delta_loglog_horizon_measured"] / item["delta_loglog_horizon_law"]
                                       if _finite(item["delta_loglog_horizon_measured"]) and d_log_beta != 0 else math.nan)
            item["n_score_uncertainty_bounded_pairs"] = sum(
                all(_finite(row.get(key)) and row[key] > 1.0
                    for row in (n_rows[u], b_rows[u]) for key in ("uncertainty_lower", "uncertainty_upper"))
                for u in common)
            item.update(reference_gamma_2=REFERENCE_EXCHANGE["gamma_2"], reference_gamma_3=REFERENCE_EXCHANGE["gamma_3"])
            out.append(item)
    # The endpoint summary is the same estimate, including its bootstrap draws.
    if len(front) >= 3:
        out.extend([{**item, "comparison": "front_ends"} for item in out
                    if item["narrow_control"] == front[0] and item["broad_control"] == front[-1]])
    # Whole-front regression of log log H on log S over per-seed points.
    for axis, field in (("canonical", "stability_canonical"), ("empirical", "stability_empirical")):
        points = [n for n in networks if n["control_id"] in front and n["resolved"] and n["horizon_point_resolved"]]
        units = sorted({n["seed"] for n in points})

        def statistic(picked, points=points, field=field):
            x, y = [], []
            for u in picked:
                for n in points:
                    if n["seed"] == u:
                        x.append(math.log(n[field]))
                        y.append(_loglog(n["horizon"]))
            return ols_slope(x, y)
        boot = unit_bootstrap(units, statistic, replicates, rng)
        out.append(dict(comparison="front_regression", narrow_control=front[0] if front else None, broad_control=front[-1] if front else None,
                        stability_axis=axis, n_common_seeds=len(units), n_uncensored_pairs=len(points),
                        paired_secant=boot["estimate"], paired_secant_lower=boot["lower"], paired_secant_upper=boot["upper"],
                        reference_gamma_2=REFERENCE_EXCHANGE["gamma_2"], reference_gamma_3=REFERENCE_EXCHANGE["gamma_3"]))
    return out


def reach_law_table(groups: list[dict], bundle: dict) -> list[dict]:
    """Reach-law predictions anchored at the narrowest front control, against the measured horizons."""
    by_id = {g["control_id"]: g for g in groups}
    front = [c for c in bundle["front"] if c in by_id and _finite(by_id[c].get("mean_reach_constant"))]
    if not front:
        return []
    anchor = max(front, key=lambda c: by_id[c]["mean_beta"])
    constant = by_id[anchor]["mean_reach_constant"]
    out = []
    for g in groups:
        if not _finite(g.get("mean_beta")):
            continue
        log_predicted = constant / g["mean_beta"]
        measured = g.get("geometric_mean_horizon", math.nan)
        bound = g.get("geometric_mean_horizon_at_bound", math.nan)
        out.append(dict(control_id=g["control_id"], kappa=g["kappa"], eta=g["eta"], on_registered_front=g["on_registered_front"],
                        anchor_control=anchor, anchor_reach_constant=constant, mean_beta=g["mean_beta"],
                        log_predicted_horizon=log_predicted, predicted_horizon=math.exp(log_predicted) if log_predicted < 700 else math.inf,
                        measured_geometric_horizon=measured, measured_geometric_horizon_at_bound=bound,
                        n_uncensored=g["n_uncensored"], n_resolved=g["n_resolved"],
                        mean_reach_constant=g.get("mean_reach_constant", math.nan),
                        log_ratio_uncensored=(log_predicted - math.log(measured)) if _finite(measured) and measured > 0 else math.nan,
                        log_ratio_at_bound=(log_predicted - math.log(bound)) if _finite(bound) and bound > 0 else math.nan))
    return out


# ----------------------------------------------------------------------------- boundary-response diagnostics
def _response_row(experiment, section, control_id, seed, eta, horizon, amplitude, beta, information,
                  variance, gain, *, chart, spectrum_scope, family_flag=False):
    values = dict(beta=_float(beta), information=_float(information), variance=_float(variance), gain=_float(gain))
    valid = all(_finite(v) and v > 0 for v in values.values())
    return dict(experiment=experiment, label=LABELS[experiment], section=section, control_id=control_id,
        seed=int(seed), eta=float(eta), response_updates=int(horizon), log_kick=float(amplitude),
        coordinate_chart=chart, spectrum_scope=spectrum_scope, family_flag=bool(family_flag),
        log_resolved=valid, failure="" if valid else "response_or_spectrum_unavailable_or_zero",
        fitted_product=values["information"]*values["gain"]**2 if valid else math.nan,
        spread_weighted_product=values["variance"]*values["gain"]**2 if valid else math.nan, **values)


def load_boundary_responses(archives, bundles):
    """Read already measured kicks, keeping their own baseline and horizon explicit."""
    rows, sources = [], []
    if "decoupling" in bundles:
        root = Path(archives["decoupling"])
        path = root/"all_neurons/responses.csv"
        if path.is_file():
            cfg = _json(root/"resolved_config.json")
            sources.append(path)
            seeds = {(n["control_id"], n["seed_index"]-1): n["seed"] for n in bundles["decoupling"]["networks"]}
            for r in _csv(path):
                if int(r["elapsed_updates"]) != cfg["primary_response_time"] or float(r["amplitude"]) != min(cfg["amplitudes"]):
                    continue
                index = int(r["control_index"])
                rows.append(_response_row("decoupling", f"kappa={cfg['kappa_act']:g}", f"c{index}",
                    seeds[(f"c{index}", int(r["replica"]))], cfg["control_values"][index], int(r["elapsed_updates"]), r["amplitude"],
                    r["beta_hat"], r["fitted_fisher_information"], r["empirical_tilt_information"], abs(_float(r["signed_gain"])),
                    chart="z=log(eta_G); directional absolute finite-horizon gain",
                    spectrum_scope="unperturbed center at the same response horizon",
                    family_flag=_float(r["family_ks"]) > cfg["family_ks_tolerance"]))
    if "maintenance" in bundles:
        root = Path(archives["maintenance"])
        path = root/"validation_responses.csv"
        if path.is_file():
            cfg = _json(root/"resolved_config.json")
            sources.append(path)
            grouped = {}
            for r in _csv(path):
                if r["phase"] != "validation":
                    continue
                key = (int(r["control_index"]), int(r["seed"]), int(r["elapsed_updates"]), float(r["amplitude"]))
                grouped.setdefault(key, {})[int(r["direction"])] = r
            for (index, seed, horizon, amplitude), directions in sorted(grouped.items()):
                center = directions.get(0, {})
                lo, hi = (_float(directions.get(d, {}).get("beta_hat")) for d in (-1, 1))
                gain = abs((hi-lo)/(2*amplitude)) if amplitude > 0 else math.nan
                rows.append(_response_row("maintenance", f"kappa={cfg['kappa_act']:g}", f"c{index}", seed,
                    cfg["control_values"][index], horizon, amplitude,
                    center.get("beta_hat"), center.get("fitted_fisher_information"), center.get("empirical_tilt_information"), gain,
                    chart="z=log(eta_G); directional absolute finite-horizon gain",
                    spectrum_scope="unperturbed center at this response horizon, not the earlier origin",
                    family_flag=_float(center.get("family_ks")) > cfg["family_ks_tolerance"]))
    if "navigation" in bundles:
        cfg = _json(Path(archives["navigation_development"])/"resolved_config.json.gz")["navigation"]
        if list(cfg["coordinate_scale"]) != [1., 1.]:
            raise ValueError("navigation response diagnostic requires the archived unit-scale log chart")
        for n in bundles["navigation"]["networks"]:
            if n["kind"] != "frozen":
                continue
            r = n["record"]
            rows.append(_response_row("navigation", n["section"], n["control_id"], n["seed"], n["eta"],
                cfg["response_updates"], cfg["probe_log_step"], r.get("beta_diagnostic"), r.get("information_diagnostic"),
                r.get("empirical_information"), r.get("gain_norm"),
                chart="z=(log(kappa_act),log(eta_G)); two-direction finite-horizon norm, unit coordinate scales",
                spectrum_scope="frozen origin/reset-batch spectrum with response after the declared further updates",
                family_flag=r.get("family_adequate") is False))
    return rows, sources


def response_components(delta_log_beta, delta_log_gain, delta_log_information, delta_log_variance):
    """Observed finite-range exponents and algebraic product decomposition."""
    db, dg, di, dv = [float(np.mean(x)) if len(x) else math.nan
                       for x in (delta_log_beta, delta_log_gain, delta_log_information, delta_log_variance)]
    divide = lambda x: x/db if _finite(db) and db != 0 else math.nan
    p, gc, gv = divide(dg), -divide(di), -divide(dv)
    fitted, empirical = divide(di+2*dg), divide(dv+2*dg)
    return dict(response_exponent_p=p, gamma_c_section=gc, gamma_variance_proxy=gv,
        fitted_product_exponent=fitted, spread_product_exponent=empirical,
        fitted_identity_error=fitted-(2*p-gc), spread_identity_error=empirical-(2*p-gv),
        delta_log_beta=db, delta_log_gain=dg, delta_log_information=di, delta_log_variance=dv,
        delta_log_fitted_product=di+2*dg, delta_log_spread_product=dv+2*dg)


def boundary_response_summary(rows, *, replicates, rng):
    """Endpoint contrasts along each diffusion path; no automatic verdict."""
    groups = {}
    for r in rows:
        groups.setdefault((r["experiment"], r["section"], r["response_updates"], r["log_kick"]), []).append(r)
    out = []
    for key, members in sorted(groups.items()):
        controls = sorted({r["control_id"] for r in members}, key=lambda c: next(r["eta"] for r in members if r["control_id"] == c))
        if len(controls) < 2:
            continue
        narrow, broad = controls[0], controls[-1]
        first = {r["seed"]: r for r in members if r["control_id"] == narrow}
        last = {r["seed"]: r for r in members if r["control_id"] == broad}
        planned = sorted(set(first)|set(last))
        paired = [u for u in planned if u in first and u in last and first[u]["log_resolved"] and last[u]["log_resolved"]]
        item = dict(experiment=key[0], label=LABELS[key[0]], section=key[1], response_updates=key[2], log_kick=key[3],
            narrow_control=narrow, broad_control=broad, n_planned_pairs=len(planned), n_resolved_pairs=len(paired),
            unavailable_pair_ids=[u for u in planned if u not in paired], coordinate_chart=members[0]["coordinate_chart"],
            spectrum_scope=members[0]["spectrum_scope"], n_pairs_with_family_flag=sum(first[u]["family_flag"] or last[u]["family_flag"] for u in paired),
            n_gain_decreases=sum(last[u]["gain"] < first[u]["gain"] for u in paired),
            n_information_increases=sum(last[u]["information"] > first[u]["information"] for u in paired),
            n_fitted_product_decreases=sum(last[u]["fitted_product"] < first[u]["fitted_product"] for u in paired),
            n_spread_product_decreases=sum(last[u]["spread_weighted_product"] < first[u]["spread_weighted_product"] for u in paired))
        def statistic(units):
            differences = [[math.log(last[u][field])-math.log(first[u][field]) for u in units]
                           for field in ("beta", "gain", "information", "variance")]
            return response_components(*differences)
        _flatten_joint(item, joint_unit_bootstrap(paired, statistic, replicates, rng))
        for field in ("gain", "information", "variance", "fitted_product", "spread_weighted_product"):
            item["narrow_mean_"+field] = _mean([first[u][field] for u in paired])
            item["broad_mean_"+field] = _mean([last[u][field] for u in paired])
        out.append(item)
    return out


# ----------------------------------------------------------------------------- figures
def _style():
    from rstlib.analysis import plotting
    return plotting


MARKERS = dict(decoupling="o", maintenance="s", navigation="^")


def plot_canonical(rows: list[dict], groups: list[dict], windows: dict, output: Path) -> None:
    plotting = _style()
    plt = plotting.plt
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    colors = {"decoupling": plotting.COLORS["gray"], "maintenance": plotting.COLORS["steer"], "navigation": plotting.COLORS["reach"]}
    kappa_shades = {}
    primary = [r for r in rows if r["resolved"] and r["kind"] == PRIMARY_KIND[r["experiment"]]]
    for r in primary:
        kappa_shades.setdefault((r["experiment"], r["kappa"]), None)
    navigation_kappas = sorted({k for e, k in kappa_shades if e == "navigation"})
    blues = ["#9ec5e6", "#2563a8", "#0b2e59"]
    for i, kappa in enumerate(navigation_kappas):
        kappa_shades[("navigation", kappa)] = blues[min(i, len(blues) - 1)]
    for key in kappa_shades:
        if kappa_shades[key] is None:
            kappa_shades[key] = colors[key[0]]
    ax = axes[0]
    for (experiment, kappa), color in kappa_shades.items():
        pts = [r for r in primary if r["experiment"] == experiment and r["kappa"] == kappa]
        if not pts:
            continue
        label = f"{LABELS[experiment]}, $\\kappa_{{\\mathrm{{act}}}}={kappa:g}$"
        good = [r for r in pts if not r["flagged"]]
        bad = [r for r in pts if r["flagged"]]
        if good:
            ax.scatter([r["beta"] for r in good], [r["variance"] for r in good], s=14, marker=MARKERS[experiment], color=color, alpha=.75, label=label, linewidths=0)
        if bad:
            ax.scatter([r["beta"] for r in bad], [r["variance"] for r in bad], s=18, marker=MARKERS[experiment], facecolors="none", edgecolors=color, alpha=.9, linewidths=.8)
    betas = np.logspace(math.log10(min(r["beta"] for r in primary)) - .1, math.log10(max(r["beta"] for r in primary)) + .1, 200)
    (tau_min, tau_max), = {tuple(w) for w in windows.values()} or {(10., 1.2e5)}
    ax.plot(betas, [truncated_pareto_fisher(b, tau_min, tau_max) for b in betas], ls="--", color="k", lw=1, label="$\\mathcal{I}_c(\\beta)$")
    ax.plot(betas, 1 / betas**2, ls=":", color="k", lw=1, label="$\\beta^{-2}$")
    c = math.log(tau_max / tau_min)
    ax.axhline(c * c / 12, color=plotting.COLORS["boundary"], lw=.8, ls="-.", label="$c^2/12$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(min(r["variance"] for r in primary) * .6, c * c / 12 * 3.0)
    ax.set_xlabel("fitted exponent $\\widehat\\beta_T$")
    ax.set_ylabel("tail spread $\\widehat V$ (variance of $\\log\\tau$ on the window)")
    ax.set_title("Empirical spread against the canonical curves (open: KS above tolerance)", fontsize=8)
    ax.legend(fontsize=6, frameon=False, ncol=2)
    plotting.style_axes(ax)
    ax = axes[1]
    for (experiment, kappa), color in kappa_shades.items():
        pts = [r for r in primary if r["experiment"] == experiment and r["kappa"] == kappa]
        if not pts:
            continue
        good = [r for r in pts if not r["flagged"]]
        bad = [r for r in pts if r["flagged"]]
        if good:
            ax.scatter([r["beta"] for r in good], [r["ratio"] for r in good], s=14, marker=MARKERS[experiment], color=color, alpha=.75, linewidths=0)
        if bad:
            ax.scatter([r["beta"] for r in bad], [r["ratio"] for r in bad], s=18, marker=MARKERS[experiment], facecolors="none", edgecolors=color, alpha=.9, linewidths=.8)
    for g in groups:
        if g["kind"] == PRIMARY_KIND[g["experiment"]] and _finite(g.get("mean_ratio")):
            color = kappa_shades.get((g["experiment"], g["kappa"]), "k")
            ax.errorbar(g["mean_beta"], g["mean_ratio"], yerr=[[g["mean_ratio"] - g["mean_ratio_lower"]], [g["mean_ratio_upper"] - g["mean_ratio"]]],
                        fmt="_", color=color, ms=9, mew=1.4, capsize=2, elinewidth=.8, zorder=5)
    ax.axhline(1.0, color="k", lw=.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("fitted exponent $\\widehat\\beta_T$")
    ax.set_ylabel("$\\widehat V/\\mathcal{I}_c(\\widehat\\beta_T)$")
    ax.set_title("Ratio to the canonical information (bars: control means, seed bootstrap)", fontsize=8)
    plotting.style_axes(ax)
    fig.tight_layout()
    plotting.save_png(fig, output / "canonical_scaling.png", plotting.DPI_COMPLEX)


def plot_slopes(slopes: list[dict], output: Path) -> None:
    plotting = _style()
    plt = plotting.plt
    items = [s for s in slopes if s.get("status") == "ok" and s["kind"] == PRIMARY_KIND.get(s["experiment"], "primary")]
    if not items:
        return
    fig, ax = plt.subplots(figsize=(max(5.0, .85 * len(items) + 2.0), 3.8))
    xs = np.arange(len(items))
    short = {"family_adequate": "adequate", "registered_front": "front", "all": "all"}
    for offset, (name, color, marker) in enumerate((("variance", plotting.COLORS["reach"], "o"), ("information", plotting.COLORS["stability"], "s"), ("ratio", plotting.COLORS["steer"], "^"))):
        est = np.array([s[f"slope_{name}"] for s in items])
        lo = np.array([s[f"slope_{name}_lower"] for s in items])
        hi = np.array([s[f"slope_{name}_upper"] for s in items])
        ax.errorbar(xs + (offset - 1) * .22, est, yerr=[est - lo, hi - est], fmt=marker, color=color, ms=4, capsize=2, elinewidth=.8,
                    label={"variance": "$\\widehat V$", "information": "$\\mathcal{I}_c(\\widehat\\beta_T)$", "ratio": "$\\widehat V/\\mathcal{I}_c$"}[name])
    ax.axhline(-2.0, color="k", ls=":", lw=.8, label="$\\beta^{-2}$ (unbounded canonical)")
    ax.axhline(0.0, color="k", lw=.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{s['label']}\n{s['section']}\n{short.get(s['subset'], s['subset'])}" for s in items], fontsize=6)
    ax.set_ylabel("log-log slope against $\\widehat\\beta_T$")
    ax.set_title("Pooled OLS slopes along iso-drift sections (95% whole-seed bootstrap intervals)", fontsize=8)
    low = min(s["slope_variance_lower"] for s in items if _finite(s["slope_variance_lower"]))
    ax.set_ylim(min(low, -2.0) - .45, .15)
    ax.legend(fontsize=6, frameon=False, ncol=4, loc="lower center")
    plotting.style_axes(ax)
    fig.tight_layout()
    plotting.save_png(fig, output / "canonical_slopes.png", plotting.DPI_COMPLEX)


def plot_exchange(networks: list[dict], groups: list[dict], secants: list[dict], bundle: dict, output: Path) -> None:
    plotting = _style()
    plt = plotting.plt
    by_id = {g["control_id"]: g for g in groups}
    front = [c for c in bundle["front"] if c in by_id]
    if not front:
        return
    front.sort(key=lambda c: -by_id[c]["mean_beta"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ax = axes[0]
    shades = ["#0b2e59", "#2563a8", "#9ec5e6", "#d97706", "#2f8f46"]
    for i, cid in enumerate(front):
        pts = [n for n in networks if n["control_id"] == cid and n["resolved"] and n["horizon_point_resolved"]]
        color = shades[i % len(shades)]
        ax.scatter([math.log(n["stability_canonical"]) for n in pts], [_loglog(n["horizon"]) for n in pts], s=14, color=color, alpha=.7, linewidths=0,
                   label=f"{cid} ($\\bar\\beta={by_id[cid]['mean_beta']:.2f}$)")
        g = by_id[cid]
        if _finite(g.get("mean_log_horizon")):
            lower = [n["horizon_lower"] for n in pts if _finite(n.get("horizon_lower"))]
            upper = [n["horizon_upper"] for n in pts if _finite(n.get("horizon_upper"))]
            y = math.log(g["mean_log_horizon"])
            yerr = [[y - _loglog(float(np.exp(np.mean(np.log(lower)))))] if lower else [0], [_loglog(float(np.exp(np.mean(np.log(upper))))) - y] if upper else [0]]
            ax.errorbar(g["mean_log_stability_canonical"], y, yerr=yerr, fmt="D", color=color, ms=5, capsize=3, elinewidth=1, zorder=5)
    anchor = by_id[front[0]]
    if _finite(anchor.get("mean_log_horizon")):
        x0, y0 = anchor["mean_log_stability_canonical"], math.log(anchor["mean_log_horizon"])
        xs = np.linspace(x0 - 1.2, x0 + .1, 50)
        for name, slope, ls in (("$-1/2$", -.5, "--"), ("$-1/3$", -1 / 3, ":")):
            ax.plot(xs, y0 + slope * (xs - x0), color="k", ls=ls, lw=.8, label=f"reference slope {name}")
        # Reach law log H = A/beta with the finite-window canonical stability as the abscissa.
        (tau_min, tau_max) = bundle["window"]
        betas = np.linspace(anchor["mean_beta"] * .55, anchor["mean_beta"] * 1.05, 60)
        constant = anchor["mean_reach_constant"]
        xl = [math.log(1.0 / truncated_pareto_fisher(b, tau_min, tau_max)) for b in betas]
        yl = [math.log(constant / b) for b in betas]
        ax.plot(xl, yl, color=plotting.COLORS["boundary"], lw=1, label="reach law $\\log H=A/\\beta$ on this axis")
    ax.set_xlabel("$\\log\\,\\widehat{\\mathcal{S}}_{\\mathrm F,c}$ (fitted finite-window stability)")
    ax.set_ylabel("$\\log\\widehat{\\mathcal{R}}_N$ (descriptive probe reach)")
    ax.set_title("Front exchange: per-seed points, control means with mean-curve brackets", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    plotting.style_axes(ax)
    ax = axes[1]
    sections = sorted({n["section"] for n in networks})
    blues = {s: ["#9ec5e6", "#2563a8", "#0b2e59"][min(i, 2)] for i, s in enumerate(sections)}
    for section in sections:
        pts = [n for n in networks if n["section"] == section and n["resolved"]]
        clear = [n for n in pts if n["horizon_point_resolved"]]
        censored = [n for n in pts if n["horizon_censored"]]
        bracket_only = [n for n in pts if not n["horizon_point_resolved"] and not n["horizon_censored"]
                        and _finite(n.get("horizon_lower")) and _finite(n.get("horizon_upper"))]
        if clear:
            ax.errorbar([n["inverse_beta"] for n in clear], [n["log_horizon"] for n in clear],
                        yerr=[[n["log_horizon"] - math.log(n["horizon_lower"]) if _finite(n.get("horizon_lower")) else 0 for n in clear],
                              [math.log(n["horizon_upper"]) - n["log_horizon"] if _finite(n.get("horizon_upper")) else 0 for n in clear]],
                        fmt="^", ms=3, color=blues[section], ecolor=blues[section], elinewidth=.4, capsize=0, alpha=.8, label=f"{section}")
        if censored:
            ax.scatter([n["inverse_beta"] for n in censored], [n["log_horizon_lower_bound"] for n in censored], marker="$\\uparrow$", s=26, color=blues[section], alpha=.8)
        if bracket_only:
            ax.vlines([n["inverse_beta"] for n in bracket_only], [math.log(n["horizon_lower"]) for n in bracket_only],
                      [math.log(n["horizon_upper"]) for n in bracket_only], color=blues[section], linewidth=.8)
    resolved_points = [n for n in networks if n["resolved"]]
    grid_max = max((n["grid_max"] for n in networks if _finite(n.get("grid_max"))), default=None)
    y_low = min([n["log_horizon"] for n in resolved_points if _finite(n.get("log_horizon"))] +
                [math.log(n["horizon_lower"]) for n in resolved_points if _finite(n.get("horizon_lower"))]) - .4
    y_high = (math.log(grid_max) if grid_max else max(n["log_horizon"] for n in resolved_points if _finite(n.get("log_horizon")))) + 1.2
    if _finite(anchor.get("mean_reach_constant")):
        xs = np.linspace(1.0, max(n["inverse_beta"] for n in resolved_points) * 1.02, 200)
        ys = anchor["mean_reach_constant"] * xs
        ax.plot(xs[ys <= y_high], ys[ys <= y_high], color=plotting.COLORS["boundary"], lw=1,
                label=f"$\\log H=A/\\beta$, $A={anchor['mean_reach_constant']:.2f}$ at {front[0]}")
    if grid_max:
        ax.axhline(math.log(grid_max), color="k", ls=":", lw=.8, label=f"largest lag {grid_max:g}")
    ax.set_ylim(y_low, y_high)
    ax.set_xlabel("$1/\\widehat\\beta_T$")
    ax.set_ylabel("$\\widehat{\\mathcal{R}}_N=\\log \\widehat{\\mathcal H}_N$ (arrows: lower bounds)")
    ax.set_title("Absolute reach law over the chart; bars are mean-curve brackets", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    plotting.style_axes(ax)
    fig.tight_layout()
    plotting.save_png(fig, output / "exchange_front.png", plotting.DPI_COMPLEX)


# ----------------------------------------------------------------------------- report
def _fmt(value, digits=3):
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and math.isinf(value):
        return "+∞" if value > 0 else "−∞"
    if _finite(value):
        if digits == 0:
            return f"{value:,.0f}"
        return f"{value:.{digits}f}" if abs(value) < 1e4 else f"{value:.3g}"
    return "–"


def _interval(est, lo, hi, digits=3):
    return f"{_fmt(est, digits)} [{_fmt(lo, digits)}, {_fmt(hi, digits)}]"


def write_report(output: Path, *, bundles: dict, rows: list[dict], groups: list[dict], slopes: list[dict],
                 exchange_rows: list[dict], exchange_group_rows: list[dict], secants: list[dict], law: list[dict],
                 metadata: dict, response_summary: list[dict] = (), retention: dict | None = None,
                 information_check: dict | None = None) -> None:
    lines = ["# Preliminary canonical-scaling and exchange-rate diagnostic", "",
             f"Generated {metadata['generated_utc']}. Exploratory; not a registered analysis stage.", "", SCOPE, ""]
    lines += ["## Inputs", ""]
    for name, bundle in bundles.items():
        n_res = sum(1 for r in rows if r["experiment"] == name and r["kind"] == PRIMARY_KIND[name] and r["resolved"])
        n_all = sum(1 for r in rows if r["experiment"] == name and r["kind"] == PRIMARY_KIND[name])
        discrepancy = metadata["archive_max_discrepancy"].get(name)
        lines.append(f"- {LABELS[name]} ({name}): {bundle['observation']}; window [{bundle['window'][0]:g}, {bundle['window'][1]:g}]; "
                     f"{n_res}/{n_all} primary spectra resolved; largest difference from the archived values "
                     f"{f'{discrepancy:.1e}' if _finite(discrepancy) else 'not available'}.")
    if information_check is not None:
        lines += [""] + navigation_information_check.report_lines(information_check)
    if retention is not None:
        lines += [""]+retention_analysis.report_lines(retention, _fmt, _interval)
    lines += ["", "## What the Fisher boundary table can be checked against", "",
        "The manuscript's `tab:fisher_boundary_summary` concerns unbounded support and the original control coordinates omega. "
        "Its canonical gamma=2 is an exact identity within the canonical family; 2<gamma<=3 is a modeled faster rate. "
        "The last two reference rows assume regular broadening with drift bounded above and away from zero, as in the manuscript table. "
        "Neither exponent is inferred by plotting the fitted I_c(beta). These fixed-window archives instead support the following checks:", "",
        "| Quantity | Unbounded gamma=2 reference | Modeled gamma>2 reference | Observable here | Not measured here |",
        "|---|---|---|---|---|"]
    for r in BOUNDARY_COVERAGE:
        lines.append("| " + " | ".join(r[k] for k in ("quantity", "unbounded_gamma_2", "modeled_gamma_above_2", "available", "unavailable")) + " |")
    lines += ["", "At fixed log-width c, I_c=beta^-2-c^2 exp(beta*c)/(exp(beta*c)-1)^2 tends to c^2/12. "
        "The local model elasticity gamma_c=-d log I_c/d log beta therefore approaches zero at the broad edge and two when beta*c is large. "
        "The empirical variance exponent gamma_V=-slope(log V,log beta) obeys gamma_V=gamma_c,section-slope(log(V/I_c),log beta) "
        "for the same OLS points. That decomposition is algebraic; V is empirical spread and is Fisher information only under the canonical tilt family. "
        "A finite-range gamma_V above or below two does not identify the unbounded stationary-family gamma or the full determinant.", "",
        "## Summary of the numbers", ""]
    primary_groups = [g for g in groups if g["kind"] == PRIMARY_KIND[g["experiment"]] and _finite(g.get("mean_ratio"))]
    if primary_groups:
        lo, hi = min(primary_groups, key=lambda g: g["mean_beta"]), max(primary_groups, key=lambda g: g["mean_beta"])
        lines.append(f"- Across the primary observations the control-mean ratio V/I_c runs from {_fmt(lo['mean_ratio'], 2)} at "
                     f"mean beta {_fmt(lo['mean_beta'], 2)} ({lo['label']}, {lo['control_id']}) to {_fmt(hi['mean_ratio'], 2)} at mean beta "
                     f"{_fmt(hi['mean_beta'], 2)} ({hi['label']}, {hi['control_id']}); {sum(1 for g in primary_groups if not g['family_adequate'])} "
                     f"of {len(primary_groups)} controls fail the family-adequacy screen (mean KS above tolerance or more than half the seeds flagged).")
    for s in slopes:
        if s.get("status") == "ok" and s["subset"] == "registered_front" and s["kind"] == PRIMARY_KIND.get(s["experiment"], "primary"):
            lines.append(f"- Registered front ({s['controls']}): slope of V {_interval(s['slope_variance'], s['slope_variance_lower'], s['slope_variance_upper'], 2)}, "
                         f"of I_c(beta) at the same exponents {_interval(s['slope_information'], s['slope_information_lower'], s['slope_information_upper'], 2)}, "
                         f"of the ratio {_interval(s['slope_ratio'], s['slope_ratio_lower'], s['slope_ratio_upper'], 2)}; mean KS {_fmt(s['mean_ks'])}, "
                         f"flagged fraction {_fmt(s['flagged_fraction'], 2)}.")
            front_rows = [r for r in rows if r["experiment"] == s["experiment"] and r["kind"] == s["kind"]
                          and r["resolved"] and r["control_id"] in s["controls"].split()]
            within_seed = [ols_slope([math.log(r["beta"]) for r in front_rows if r["seed"] == seed],
                                    [math.log(r["variance"]) for r in front_rows if r["seed"] == seed])
                           for seed in sorted({r["seed"] for r in front_rows})]
            lines.append(f"  This is pooled OLS across {s['n_points']} network-control points, resampling whole seeds. "
                         f"The mean of the within-seed OLS slopes is {_fmt(_mean(within_seed), 2)}; "
                         "these are different estimands, not a correction from control means to seed-level data.")
    for s in slopes:
        if s.get("status") == "ok" and s["experiment"] == "all":
            lines.append(f"- All family-adequate controls pooled ({s['n_points']} spectra, beta {_fmt(s['beta_min'], 2)}–{_fmt(s['beta_max'], 2)}): "
                         f"slope of V {_interval(s['slope_variance'], s['slope_variance_lower'], s['slope_variance_upper'], 2)}, of I_c "
                         f"{_interval(s['slope_information'], s['slope_information_lower'], s['slope_information_upper'], 2)}.")
    for s in secants:
        if s["comparison"] == "front_ends":
            lines.append(f"- Front ends {s['narrow_control']} → {s['broad_control']}, {s['stability_axis']} stability axis: paired secant "
                         f"{_interval(s['paired_secant'], s['paired_secant_lower'], s['paired_secant_upper'], 2)} over {s['n_uncensored_pairs']}/{s['n_common_seeds']} "
                         f"uncensored pairs (lag-grid bracket range [{_fmt(s['bracket_secant_min'], 2)}, {_fmt(s['bracket_secant_max'], 2)}]"
                         + (f"; registered coordinates {_fmt(s['registered_secant'], 2)}" if _finite(s.get("registered_secant")) else "")
                         + f"); law-implied on the same seed pairs and axis {_fmt(s['law_secant'], 2)}; "
                         f"constant references -0.50 and -0.33; shortfall ratio {_fmt(s['shortfall_ratio'], 2)}. "
                         f"{s['n_score_uncertainty_bounded_pairs']}/{s['n_common_seeds']} pairs have finite upper and lower "
                         "horizon bounds after propagating the archived score intervals.")
    if exchange_rows:
        censored = sum(1 for n in exchange_rows if n["resolved"] and n["horizon_censored"])
        uninterpolated = sum(1 for n in exchange_rows if n["resolved"] and not n["horizon_point_resolved"] and not n["horizon_censored"])
        resolved = sum(1 for n in exchange_rows if n["resolved"])
        grid_max = max((n["grid_max"] for n in exchange_rows if _finite(n.get("grid_max"))), default=None)
        lines.append(f"- {censored} of {resolved} resolved navigation networks have right-censored horizons (mean score curve above "
                     f"threshold at the largest lag{f' {grid_max:g}' if grid_max else ''}); they enter the exchange tables only as lower bounds.")
        if uninterpolated:
            lines.append(f"- {uninterpolated} additional horizons have a saved interval but no descriptive interpolation; "
                         "their intervals are retained separately from right censoring and they do not enter point secants.")
    lines += ["", "## Canonical scaling: control means (primary observation of each experiment)", "",
              "| Experiment | kind | section | control | eta | n | mean beta | beta*c | I_c*beta^2 | local gamma_c | mean V | mean I_c | V/I_c [95% CI] | mean KS | KS flagged | adequate |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in groups:
        if g["kind"] != PRIMARY_KIND[g["experiment"]] or not _finite(g.get("mean_beta")):
            continue
        lines.append(f"| {g['label']} | {g['kind']} | {g['section']} | {g['control_id']} | {g['eta']:g} | {g['n_resolved']}/{g['n_planned']} | "
                     f"{_fmt(g['mean_beta'])} | {_fmt(g['mean_beta_times_width'])} | {_fmt(g['mean_truncation_ratio'])} | {_fmt(g['mean_local_gamma_c'])} | "
                     f"{_fmt(g['mean_variance'])} | {_fmt(g['mean_information'])} | "
                     f"{_interval(g['mean_ratio'], g['mean_ratio_lower'], g['mean_ratio_upper'])} | {_fmt(g['mean_ks'])} | "
                     f"{_fmt(g['flagged_fraction'], 2)} | {_fmt(g['family_adequate'])} |")
    lines += ["", "## Canonical scaling: paired whole-seed log-log slopes against beta", "",
              "Pooled OLS slopes of log V, of log I_c(beta) at the fitted exponents, and of their ratio, with 95% whole-seed bootstrap "
              "intervals. Resampling preserves the pairing across controls; the point estimate also includes between-seed variation. "
              "The unbounded canonical law gives -2 for both V and I_c; the finite window flattens I_c toward 0 "
              "as beta decreases. The ratio slope is the algebraic contribution of the changing moment discrepancy, "
              "not an independent estimate of a causal effect. The family-adequate subset uses the descriptive aggregate "
              "screen defined above, not a new experiment qualification rule.", "",
              "| Experiment | kind | section | subset | controls | n points | beta range | mean KS | slope V [CI] | slope I_c [CI] | slope V/I_c [CI] |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in slopes:
        if s.get("status") != "ok":
            continue
        lines.append(f"| {s['label']} | {s['kind']} | {s['section']} | {s['subset']} | {s['n_controls']} | {s['n_points']} | "
                     f"{_fmt(s['beta_min'], 2)}–{_fmt(s['beta_max'], 2)} | {_fmt(s['mean_ks'])} | "
                     f"{_interval(s['slope_variance'], s['slope_variance_lower'], s['slope_variance_upper'], 2)} | "
                     f"{_interval(s['slope_information'], s['slope_information_lower'], s['slope_information_upper'], 2)} | "
                     f"{_interval(s['slope_ratio'], s['slope_ratio_lower'], s['slope_ratio_upper'], 2)} |")
    adjacent = [a for s in slopes if s.get("status") == "ok" and s["subset"] == "all" for a in s.get("adjacent_secants", [])]
    if adjacent:
        lines += ["", "Adjacent-control secants of log V against log beta (paired differences averaged over seeds before the ratio; "
                  "95% whole-seed bootstrap interval):", "",
                  "| Experiment | kind | section | narrow → broad | n pairs | secant [CI] |", "|---|---|---|---|---|---|"]
        for a in adjacent:
            lines.append(f"| {a['label']} | {a['kind']} | {a['section']} | {a['narrow_control']} → {a['broad_control']} | {a['n_pairs']} | "
                         f"{_interval(a['secant_variance'], a['secant_variance_lower'], a['secant_variance_upper'], 2)} |")
    if response_summary:
        lines += ["", "## Measured response and scalar-product behavior", "",
            "For each diffusion path, p=mean Delta log hat g_z / mean Delta log hat beta_T, with the observed finite-horizon response hat g_z. "
            "Gamma_c,section=-mean Delta log I_c / mean Delta log hat beta_T; gamma_V replaces I_c by empirical V. "
            "The product exponents are exactly 2p-gamma_c,section for I_c*g_z^2 and 2p-gamma_V for V*g_z^2, "
            "using the same pairs and joint bootstrap draws. These identities do not independently validate a Fisher matrix. "
            "All original planned endpoint seeds remain counted; logarithmic summaries use the reported available positive pairs.", "",
            "The response is directional in z=log eta_G for Experiments 1 and 2, and a two-direction norm in "
            "z=(log kappa_act,log eta_G), with unit coordinate scales, for Experiment 3. "
            "For a derivative, grad_z beta=diag(kappa_act,eta_G)grad_controls beta on those measured directions; these finite-time probes are not "
            "the full mesoscopic gradient G_omega. Consequently p=1 from the boundary table is not imposed on this log chart. "
            "Experiments 1/2 use each response horizon's unperturbed-center spectrum; Experiment 3 uses its archived origin spectrum "
            "and response after 800 further updates. No stationary-drive spectrum is substituted into these products.", "",
            "| Experiment | section | horizon | endpoint pair | usable/planned | p [CI] | gamma_c,section [CI] | gamma_V [CI] | fitted product exponent [CI] | spread product exponent [CI] | fitted product decreases |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in response_summary:
            fields = ("response_exponent_p", "gamma_c_section", "gamma_variance_proxy", "fitted_product_exponent", "spread_product_exponent")
            intervals = " | ".join(_interval(r[k], r[k+"_lower"], r[k+"_upper"], 2) for k in fields)
            lines.append(f"| {r['label']} | {r['section']} | {r['response_updates']} | {r['narrow_control']} → {r['broad_control']} | "
                         f"{r['n_resolved_pairs']}/{r['n_planned_pairs']} | {intervals} | {r['n_fitted_product_decreases']}/{r['n_resolved_pairs']} |")
    if exchange_group_rows:
        nav = bundles.get("navigation", {})
        lines += ["", "## Exchange rate along the navigation front", "",
                  f"Pooled reach records ({', '.join(nav.get('reach_contracts', []))}); registered front: "
                  f"{', '.join(nav.get('front', [])) or 'none'}. Horizons are descriptive log-tau interpolations of the mean score "
                  "curve at threshold; brackets are the adjacent grid lags. Right-censored networks (mean curve above threshold at "
                  "the largest lag) carry only a lower bound. The beta and stability coordinates use training-condition "
                  "reset-batch spectra, whereas reach uses a long continuous drive; these are not matched-window spectra. "
                  "The geometric mean of each network's full-spectrum 99th percentile is shown beside beta as a descriptive "
                  "broadening check independent of the beta fit. It includes all modes rather than conditioning on the Fisher window, "
                  "and is not used to calibrate the exchange law or to change the fitted coordinate.", "",
                  "| control | kappa | eta | n | uncensored | mean beta | geometric full-spectrum tau_0.99 | mean S_c = 1/I_c [CI] | mean S_V = 1/V | geometric H, uncensored seeds [CI] | geometric H, censored at bound (≥) | registered prefix | registered S mean | front |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in exchange_group_rows:
            lines.append(f"| {g['control_id']} | {g['kappa']:g} | {g['eta']:g} | {g['n_resolved']}/{g['n_planned']} | {g['n_uncensored']} | "
                         f"{_fmt(g.get('mean_beta'))} | {_fmt(g.get('geometric_tau_q99_full'), 0)} | {_interval(g.get('mean_stability_canonical'), g.get('mean_stability_canonical_lower'), g.get('mean_stability_canonical_upper'))} | "
                         f"{_fmt(g.get('mean_stability_empirical'))} | {_interval(g.get('geometric_mean_horizon'), g.get('geometric_mean_horizon_lower'), g.get('geometric_mean_horizon_upper'), 0)} | "
                         f"{_fmt(g.get('geometric_mean_horizon_at_bound'), 0)} | "
                         f"{_fmt(g.get('registered_reach_lower'), 0)} | {_fmt(g.get('registered_stability_mean'))} | {_fmt(g['on_registered_front'])} |")
        front_groups = sorted((g for g in exchange_group_rows if g["on_registered_front"]), key=lambda g: -g["mean_beta"])
        if len(front_groups) >= 2:
            first, last = front_groups[0]["control_id"], front_groups[-1]["control_id"]
            first_rows = {r["seed"]: r for r in exchange_rows if r["control_id"] == first}
            last_rows = {r["seed"]: r for r in exchange_rows if r["control_id"] == last}
            paired = [u for u in sorted(set(first_rows) & set(last_rows)) if all(
                _finite(r.get("tau_q99_full")) and r["tau_q99_full"] > 0 for r in (first_rows[u], last_rows[u]))]
            increases = sum(last_rows[u]["tau_q99_full"] > first_rows[u]["tau_q99_full"] for u in paired)
            lines += ["", f"Full-spectrum tau_0.99 increases from {first} to {last} in {increases}/{len(paired)} available paired seeds. "
                      "Relabeling the spectral coordinate does not change the measured reach-versus-stability exchange; r_H below remains a beta-coordinate elasticity."]
        lines += ["", "### Secants of log log H against log S", "",
                  "Measured: paired secants of the descriptive horizons over the uncensored seed pairs (paired differences averaged "
                  "over seeds before the ratio; 95% whole-seed bootstrap), the same statistic over all common seeds with censored "
                  "horizons entered at their lower bound, the range implied by the mean-curve brackets of the uncensored pairs, "
                  "the secant of geometric-mean horizons, and the registered-coordinate secant (supported prefix lower bound "
                  "against stability mean). Law-implied: -Delta log beta / Delta log S for the same uncensored seed pairs and axis, i.e. what "
                  "log H = A/beta gives when S is measured as here; it equals -1/2 only when S = beta^2 exactly. Shortfall ratio: "
                  "mean paired Delta log log H measured over mean paired Delta log log H implied by the law. "
                  "The geometric and registered-coordinate secants remain separate descriptive summaries.", "",
                  "The lag-grid brackets are not confidence intervals: they only enclose the crossing of the estimated mean score curve. "
                  "The seed bootstrap likewise does not propagate within-network score uncertainty. Open score-based horizon bounds "
                  "remain open; these intervals alone do not establish statistical incompatibility with a theoretical exchange rate.", "",
                  "| comparison | narrow → broad | axis | uncensored pairs | paired secant [CI] | censored at bound | bracket range | geometric | registered | law-implied | shortfall ratio |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in secants:
            if s["comparison"] == "front_regression":
                continue
            bracket = ("–" if not _finite(s.get("bracket_secant_min")) else
                       f"[{_fmt(s['bracket_secant_min'], 2)}, {_fmt(s['bracket_secant_max'], 2)}]")
            censored = (f"{_fmt(s.get('secant_censored_at_bound'), 2)} ({s['n_censored_narrow']}+{s['n_censored_broad']} censored)"
                        if s["n_censored_narrow"] + s["n_censored_broad"] else "–")
            lines.append(f"| {s['comparison']} | {s['narrow_control']} → {s['broad_control']} | {s['stability_axis']} | {s['n_uncensored_pairs']}/{s['n_common_seeds']} | "
                         f"{_interval(s['paired_secant'], s['paired_secant_lower'], s['paired_secant_upper'], 2)} | {censored} | {bracket} | "
                         f"{_fmt(s.get('geometric_secant'), 2)} | {_fmt(s.get('registered_secant'), 2)} | {_fmt(s.get('law_secant'), 2)} | {_fmt(s.get('shortfall_ratio'), 2)} |")
        for s in secants:
            if s["comparison"] == "front_regression":
                lines.append(f"| whole-front regression | {s['narrow_control']} → {s['broad_control']} | {s['stability_axis']} | {s['n_uncensored_pairs']} points | "
                             f"{_interval(s['paired_secant'], s['paired_secant_lower'], s['paired_secant_upper'], 2)} | – | – | – | – | – |")
        lines += ["", f"Constant references: -1/2 (gamma = 2) and -1/3 (gamma = 3).", ""]
        lines += ["### Same-pair decomposition of the exchange rate", "",
            r"Write $\widehat{\mathcal R}_N=\log \widehat{\mathcal H}_N$. For exactly the same uncensored seed pairs, "
            r"$r_H=-\Delta\log\widehat{\mathcal R}_N/\Delta\log\widehat\beta_T$ and "
            r"$\gamma_{c,\mathrm{sec}}=-\Delta\log\mathcal I_c/\Delta\log\widehat\beta_T" 
            r"=\Delta\log\widehat{\mathcal S}_{\mathrm F,c}/\Delta\log\widehat\beta_T$. "
            r"The independently calculated measured secant and its algebraic decomposition "
            r"$\widehat{\mathcal E}_{ab}=-r_H/\gamma_{c,\mathrm{sec}}$ are reported side by side. "
            "Their equality is an accounting identity, not an independent theory test. "
            "The information elasticity is the secant of the fitted finite-window model; it is not an independently estimated unbounded Fisher exponent. "
            "On the empirical spread axis S_V=1/V, the corresponding denominator is gamma_V,sec=-Delta log V/Delta log beta, "
            "an empirical-variance elasticity rather than Fisher information. "
            "The unbounded reach-proxy reference on each actual stability axis is -1/gamma_axis,sec. "
            "The reference r_H=1 belongs to log H=A/beta; it is not a requirement imposed on the finite experimental horizon. "
            "This reach elasticity r_H is unrelated to the tail-amplitude exponent a in the manuscript. "
            "All terms, r_H-1, and reference contrasts are jointly bootstrapped on identical whole-seed draws; covariance and identity residuals are saved. "
            "The per-seed CSV retains every planned pair, its raw deltas, censoring and availability. It assigns no seed-bootstrap interval to an individual seed. "
            "Aggregate estimates take ratios after averaging the paired deltas, rather than averaging per-seed ratios. "
            "The separately reported whole-front OLS regression does not obey this secant identity in general. "
            "No gamma is fitted to force E to equal a target.", "",
            "| pair | axis (denominator) | pairs | information / variance elasticity [CI] | reach elasticity r_H [CI] | r_H-1 [CI] | measured $\\widehat{\\mathcal E}_{ab}$ [CI] | decomposed -r_H/gamma [CI] | unbounded-proxy reference [CI] | $\\widehat{\\mathcal E}_{ab}$ minus reference [CI] | family-flagged pairs | score-uncertainty bounds, all pairs |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in secants:
            if r["comparison"] != "front_pair":
                continue
            elasticity = "information_elasticity_secant" if r["stability_axis"] == "canonical" else "variance_elasticity_secant"
            fields = (elasticity, "reach_elasticity_secant", "reach_elasticity_minus_one", "measured_exchange", "decomposed_exchange", "law_secant", "exchange_minus_same_axis_reference")
            intervals = " | ".join(_interval(r[k], r[k+"_lower"], r[k+"_upper"], 2) for k in fields)
            bounds = f"[{_fmt(r['score_uncertainty_secant_lower'], 2)}, {_fmt(r['score_uncertainty_secant_upper'], 2)}] ({r['score_uncertainty_secant_status']})"
            lines.append(f"| {r['narrow_control']} → {r['broad_control']} | {r['stability_axis']} ({r['elasticity_symbol']}) | {r['n_uncensored_pairs']}/{r['n_common_seeds']} | "
                         f"{intervals} | {r['n_pairs_with_family_flag']}/{r['n_uncensored_pairs']} | {bounds} |")
        lines += ["", "The CSV also retains contrasts against -1/2 and -1/3, same-pair beta ranges, denominator intervals, "
            "undefined bootstrap counts and covariance. A denominator interval crossing zero signals an unstable ratio. "
            "Score-uncertainty bounds use the archived per-network simultaneous score intervals, preserving any unbounded endpoints; "
            "they are interval arithmetic, not a new simultaneous interval across seeds. "
            "These are provisional development results: spectra are reset-batch measurements whereas reach is measured under long driving. "
            "The later matched-drive comparison must recompute the secant elasticity from whichever stability axis it actually uses; "
            "analytic gamma_c at a stationary beta cannot replace the slope of a reset-spectrum stability axis. "
            "No compatibility verdict is generated; family shape, censoring, score uncertainty and measurement convention accompany the estimates.", ""]
    if law:
        lines += ["### Absolute reach law", "",
                  f"log H = A/beta with A fixed at the narrowest front control ({law[0]['anchor_control']}, A = {_fmt(law[0]['anchor_reach_constant'], 2)}): "
                  "the predicted log horizon at each control's mean exponent against the measured geometric-mean horizon over the "
                  "uncensored seeds and against the lower bound that enters censored seeds at the largest lag. The per-control "
                  "constant is the mean of beta log H over uncensored seeds; under the law it would not depend on the control. "
                  "At heavily censored controls this is a selected subset, not the full-bank constant. "
                  "This is an unbounded-law extrapolation, not a finite-window prediction: values beyond the time-scale window "
                  "cannot establish a failure of a finite-window reach law. The matched-drive and sample-budget checks remain separate.", "",
                  "| control | mean beta | predicted log H | measured log H (uncensored) | measured log H (≥, censored at bound) | log ratio (uncensored) | log ratio (≤, at bound) | per-control A [n uncensored] | front |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for item in law:
            measured = item["measured_geometric_horizon"]
            bound = item["measured_geometric_horizon_at_bound"]
            lines.append(f"| {item['control_id']} | {_fmt(item['mean_beta'])} | {_fmt(item['log_predicted_horizon'], 1)} | "
                         f"{_fmt(math.log(measured), 2) if _finite(measured) and measured > 0 else '–'} | "
                         f"{_fmt(math.log(bound), 2) if _finite(bound) and bound > 0 else '–'} | "
                         f"{_fmt(item['log_ratio_uncensored'], 1)} | {_fmt(item['log_ratio_at_bound'], 1)} | "
                         f"{_fmt(item['mean_reach_constant'], 2)} [{item['n_uncensored']}/{item['n_resolved']}] | {_fmt(item['on_registered_front'])} |")
    lines += ["", "## Files", "", "- `canonical_networks.csv`: one row per spectrum.", "- `canonical_groups.csv`: control means with seed-bootstrap intervals.",
              "- `canonical_slopes.csv`, `canonical_adjacent_secants.csv`: section slopes and adjacent secants.",
              "- `exchange_networks.csv`, `exchange_groups.csv`, `exchange_secants.csv`, `reach_law.csv`: navigation exchange tables.",
              "- `exchange_seed_components.csv`: planned per-seed front pairs, raw log differences, named elasticities and exchange decomposition; censoring and unavailable components stay explicit.",
              "- `navigation_information_controls.csv`, `navigation_information_contrasts.csv`, `navigation_information_pairs.csv`: Experiment 3 alone, all controls and paired adjacent diffusion contrasts for the model-adequacy check.",
              "- `navigation_information_metadata.json`, `exp3_information_quality.png`: scope, uncertainty conventions, and the corresponding two-panel figure.",
              "- `navigation_information_report.md`: the focused quality check using Experiment 3 alone.",
              "- `retention_predictions.csv`, `retention_summary.csv`, `retention_exchange.csv`: held-out spectral predictions and their comparison with the probe.",
              "- `retention_calibration.json`: common calibration, per-seed folds, and censored bounds.",
              "- `canonical_scaling.png`, `canonical_slopes.png`, `exchange_front.png`, `retention_bridge.png`: figures.",
              "- `run_metadata.json`: inputs, hashes, parameters.", ""]
    (output / "report.md").write_text("\n".join(lines))


# ----------------------------------------------------------------------------- driver
def run(output: Path, archives: dict, *, replicates: int, seed: int, retention_kappa: float = 2.) -> dict:
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("output is nonempty; choose a fresh directory")
    for source in archives.values():
        if source and (output == Path(source).resolve() or Path(source).resolve() in output.parents):
            raise ValueError("diagnostic output must be outside every source archive")
    rng = np.random.default_rng(seed)
    bundles = {}
    if archives.get("decoupling") and Path(archives["decoupling"]).is_dir():
        bundles["decoupling"] = load_decoupling(Path(archives["decoupling"]))
    if archives.get("maintenance") and Path(archives["maintenance"]).is_dir():
        bundles["maintenance"] = load_maintenance(Path(archives["maintenance"]))
    development = Path(archives["navigation_development"]) if archives.get("navigation_development") else None
    if development is not None and development.is_dir():
        reach = Path(archives["navigation_reach"]) if archives.get("navigation_reach") else None
        fiber = Path(archives["navigation_fiber"]) if archives.get("navigation_fiber") else None
        bundles["navigation"] = load_navigation(development, reach if reach and reach.is_dir() else None, fiber if fiber and fiber.is_dir() else None)
    if not bundles:
        raise FileNotFoundError("no archive found; pass the archive directories explicitly")
    windows = {name: tuple(b["window"]) for name, b in bundles.items()}
    tolerances = {name: b["ks_tolerance"] for name, b in bundles.items()}
    if len(set(windows.values())) != 1:
        raise ValueError(f"archives use different windows, quantities are not comparable: {windows}")
    ks_tolerance = max(tolerances.values())
    rows = []
    for name, bundle in bundles.items():
        rows.extend(measure_networks(bundle))
    groups = group_summaries(rows, replicates=replicates, rng=rng, ks_tolerance=ks_tolerance)
    group_index = {(g["experiment"], g["kind"], g["section"], g["control_id"]): g for g in groups}
    slopes = []
    for name, bundle in bundles.items():
        kinds = sorted({n["kind"] for n in bundle["networks"]})
        for kind in kinds:
            slopes.extend(section_slopes(rows, bundle["sections"], bundle["controls"], name, kind, front=bundle.get("front", []),
                                         replicates=replicates, rng=rng, ks_tolerance=ks_tolerance, group_index=group_index))
    # Pooled family-adequate slope across experiments (clusters = experiment-seed pairs; not paired across experiments).
    pooled = [r for r in rows if r["resolved"] and r["kind"] == PRIMARY_KIND[r["experiment"]]
              and group_index[(r["experiment"], r["kind"], r["section"], r["control_id"])]["family_adequate"]]
    if len(pooled) >= 3:
        points = [dict(unit=(r["experiment"], r["seed"]), log_beta=math.log(r["beta"]), log_variance=math.log(r["variance"]),
                       log_information=math.log(r["information"]), log_ratio=math.log(r["ratio"])) for r in pooled]
        units = sorted({p["unit"] for p in points})
        item = dict(experiment="all", label="all experiments", kind="primary", section="all sections", subset="family_adequate",
                    controls="pooled", n_controls=len({(r["experiment"], r["control_id"]) for r in pooled}), n_points=len(points),
                    n_seeds=len(units), status="ok", beta_min=min(r["beta"] for r in pooled), beta_max=max(r["beta"] for r in pooled),
                    mean_ks=_mean([r["ks"] for r in pooled]), flagged_fraction=_mean([float(r["flagged"]) for r in pooled]))
        _flatten_joint(item, joint_unit_bootstrap(units,
            lambda picked: slope_decomposition(points, picked), replicates, rng))
        slopes.append(item)
    exchange_rows = exchange_group_rows = secants = law = seed_components = []
    if "navigation" in bundles:
        exchange_rows = exchange_networks(rows, bundles["navigation"])
        exchange_group_rows = exchange_groups(exchange_rows, bundles["navigation"], replicates=replicates, rng=rng)
        secants = exchange_secants(exchange_rows, exchange_group_rows, bundles["navigation"], replicates=replicates, rng=rng)
        seed_components = exchange_seed_components(exchange_rows, exchange_group_rows, bundles["navigation"])
        law = reach_law_table(exchange_group_rows, bundles["navigation"])
    response_rows, response_sources = load_boundary_responses(archives, bundles)
    response_summary = boundary_response_summary(response_rows, replicates=replicates, rng=rng)
    information_check = (navigation_information_check.analyze(rows, groups, replicates=replicates, seed=seed+123)
                         if "navigation" in bundles else None)
    local_exchange = (navigation_local_exchange.analyze(
        [network["record"] for network in bundles["navigation"]["networks"]
         if network["kind"] == "frozen"], bundles["navigation"]["front"],
        bundles["navigation"]["window"], replicates=replicates, seed=seed+321)
        if "navigation" in bundles else None)
    retention = None
    retention_sources = dict(inputs=[])
    if "navigation" in bundles:
        retention_sources = load_retention_sources(bundles["navigation"], exchange_rows, archives,
                                                  archives.get("navigation_exchange"))
        retention = retention_analysis.analyze(retention_sources, bundles["navigation"], kappa=retention_kappa,
            replicates=replicates, rng=np.random.default_rng(seed+91), tail_quantities=tail_quantities, bootstrap=unit_bootstrap)
    # ---- write
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "canonical_networks.csv", [{k: v for k, v in r.items()} for r in rows])
    write_csv(output / "canonical_groups.csv", groups)
    write_csv(output / "canonical_slopes.csv", [{k: v for k, v in s.items() if k != "adjacent_secants"} for s in slopes])
    write_csv(output / "canonical_adjacent_secants.csv", [a for s in slopes for a in s.get("adjacent_secants", [])])
    write_csv(output / "boundary_coverage.csv", BOUNDARY_COVERAGE)
    write_csv(output / "boundary_response_networks.csv", response_rows)
    write_csv(output / "boundary_response_summary.csv", response_summary)
    if information_check is not None:
        write_csv(output / "navigation_information_controls.csv", information_check["controls"])
        write_csv(output / "navigation_information_contrasts.csv", information_check["adjacent_contrasts"])
        write_csv(output / "navigation_information_pairs.csv", information_check["paired_components"])
        write_json(output / "navigation_information_metadata.json", information_check["metadata"])
    if local_exchange is not None:
        write_csv(output / "local_exchange_controls.csv", local_exchange["controls"])
        write_csv(output / "local_exchange_contrasts.csv", local_exchange["contrasts"])
        write_csv(output / "local_exchange_seed_pairs.csv", local_exchange["seed_pairs"])
        write_json(output / "local_exchange_metadata.json", local_exchange["metadata"])
    if "navigation" in bundles:
        write_csv(output / "exchange_networks.csv", exchange_rows)
        write_csv(output / "exchange_groups.csv", exchange_group_rows)
        write_csv(output / "exchange_secants.csv", secants)
        write_csv(output / "exchange_seed_components.csv", seed_components)
        write_csv(output / "reach_law.csv", law)
    if retention is not None:
        write_csv(output / "retention_predictions.csv", retention["predictions"])
        write_csv(output / "retention_summary.csv", retention["summaries"])
        write_csv(output / "retention_exchange.csv", retention["exchange"])
        write_json(output / "retention_calibration.json", retention["calibrations"])
    discrepancy = {name: max([r["archive_max_discrepancy"] for r in rows if r["experiment"] == name and _finite(r["archive_max_discrepancy"])] or [math.nan])
                   for name in bundles}
    metadata = dict(
        status="complete", kind="canonical_scaling_exchange_diagnostic", generated_utc=datetime.now(timezone.utc).isoformat(),
        scope=SCOPE, window=list(windows[next(iter(windows))]), ks_tolerance=ks_tolerance, bootstrap_replicates=replicates, bootstrap_seed=seed,
        archives={name: str(Path(archives[name]).resolve()) for name in archives if archives.get(name)},
        inputs_sha256={str(p): _sha256(p) for p in sorted(
            {Path(p) for b in bundles.values() for p in b["inputs"]} | set(response_sources) | set(retention_sources["inputs"]) |
            {Path(n["spectrum"]) for b in bundles.values() for n in b["networks"] if not n["exclusion"]})
            if p.is_file()},
        spectra_read=sum(1 for r in rows if "n_observations" in r), networks_listed=len(rows),
        archive_max_discrepancy=discrepancy,
        navigation=dict(front=bundles["navigation"].get("front"), reach_contracts=bundles["navigation"].get("reach_contracts"),
                        records=bundles["navigation"].get("records_path"), planned_seeds=bundles["navigation"].get("planned_seeds")) if "navigation" in bundles else None,
        source_sha256={p: _sha256(REPOSITORY / p) for p in ("diagnostics/canonical_scaling_exchange.py",
            "diagnostics/retention_bridge.py", "diagnostics/retention_sources.py", "diagnostics/retention_analysis.py",
            "diagnostics/navigation_information_check.py",
            "diagnostics/navigation_local_exchange.py", "diagnostics/navigation_local_exchange_report.py",
            "rstlib/core/forced_spectrum.py", "rstlib/core/measurement.py")},
        uncertainty_unit="whole seeds (paired across controls within an experiment); experiment-seed clusters for the pooled slope",
        boundary_table_scope="unbounded original-coordinate references separated from finite-window/log-chart measurements; full determinant unavailable",
        local_gamma_definition="-d log I_c/d log beta, model-derived at fixed log-window width",
        full_spectrum_quantile="tau_q99_full is the 99th percentile of the entire positive finite archived tau_all array; no conditioning on the Fisher window; descriptive broadening check only",
        response_scope="finite-horizon measured log-control response; fitted and empirical-spread products separate",
        exchange_decomposition="r_H=-mean Delta log hat R_N/mean Delta log hat beta_T; gamma_c,sec=-mean Delta log I_c/mean Delta log hat beta_T; hat E_ab=-r_H/gamma_c,sec; gamma_V,sec replaces information by empirical variance on the spread axis; same paired seed draws",
        exchange_columns=dict(reach="reach_elasticity_secant", information="information_elasticity_secant (canonical axis only)",
            empirical_variance="variance_elasticity_secant (empirical spread axis only)",
            measured="measured_exchange", decomposed="decomposed_exchange",
            legacy_aliases="measured_reach_exponent=r_H; effective_stability_exponent=axis elasticity; paired_secant=measured_exchange; a_minus_one=r_H-1",
            per_seed_file="exchange_seed_components.csv; individual paired observations have no bootstrap intervals; aggregate intervals resample whole paired seeds jointly"),
        experimental_notation=dict(reach=r"\widehat{\mathcal R}_N=\log \widehat{\mathcal H}_N",
            stability=r"\widehat{\mathcal S}_{\mathrm F,c}=1/\mathcal I_c(\widehat\beta_T)",
            elasticity=r"\widehat{\mathcal E}_{ab}=\Delta\log\widehat{\mathcal R}_N/\Delta\log\widehat{\mathcal S}_{\mathrm F,c}",
            reach_dependence="r_H (reach_elasticity_secant); legacy CSV field a_minus_one means r_H-1, unrelated to tail amplitude a",
            information_dependence="gamma_c,sec (information_elasticity_secant); finite-window fitted information, not unbounded gamma"),
        retention_bridge=retention["metadata"] if retention else dict(status="navigation_archive_unavailable"),
        navigation_information_check=information_check["metadata"] if information_check else dict(status="navigation_archive_unavailable"),
        navigation_local_exchange=local_exchange["metadata"] if local_exchange else dict(status="navigation_archive_unavailable"),
        exchange_stage="development exploratory; no validation data used and no automatic equivalence decision",
    )
    write_json(output / "run_metadata.json", metadata)
    try:
        plot_canonical(rows, groups, windows, output)
        plot_slopes(slopes, output)
        if "navigation" in bundles:
            plot_exchange(exchange_rows, exchange_group_rows, secants, bundles["navigation"], output)
        if retention is not None:
            retention_analysis.plot(retention, output)
        if information_check is not None:
            navigation_information_check.plot(information_check, output)
        if local_exchange is not None:
            navigation_local_exchange_report.plot(local_exchange, output)
    except ImportError as error:  # matplotlib absent: tables and report still stand
        metadata["figures"] = f"skipped: {error}"
        write_json(output / "run_metadata.json", metadata)
    write_report(output, bundles=bundles, rows=rows, groups=groups, slopes=slopes, exchange_rows=exchange_rows,
                 exchange_group_rows=exchange_group_rows, secants=secants, law=law, metadata=metadata,
                 response_summary=response_summary, retention=retention, information_check=information_check)
    if information_check is not None:
        focused = ["# Experiment 3: finite-window information quality check", "",
                   f"Generated {metadata['generated_utc']}. Development evidence; repeat after validation.", "",
                   "Only primary frozen spectra from the navigation development chart enter this check. "
                   "The parent run_metadata.json records archive and source hashes.", ""]
        focused += navigation_information_check.report_lines(information_check)
        focused += ["![Information-model quality across the navigation chart](exp3_information_quality.png)", ""]
        (output / "navigation_information_report.md").write_text("\n".join(focused))
    if local_exchange is not None:
        focused = ["# Experiment 3: local effective exchange", "",
                   f"Generated {metadata['generated_utc']}. Development evidence; repeat after validation.", "",
                   "All operating points use the same pooled readout recipe. Archive and source hashes are in run_metadata.json.", ""]
        focused += navigation_local_exchange_report.report_lines(local_exchange)[2:]
        (output / "local_exchange_report.md").write_text("\n".join(focused))
        with (output / "report.md").open("a") as handle:
            handle.write("\n## Local exchange across the navigation chart\n\n"
                         "The [focused local-exchange report](local_exchange_report.md) covers every neighboring "
                         "operating-point pair in both control directions. It propagates paired seed and whole "
                         "evaluation-stream uncertainty, retains censored bounds, and distinguishes the measured "
                         "local exchange from the idealized unbounded and finite-window-coordinate references.\n")
    return dict(rows=rows, groups=groups, slopes=slopes, exchange=exchange_rows, exchange_groups=exchange_group_rows,
                secants=secants, seed_components=seed_components, law=law, response_rows=response_rows, response_summary=response_summary,
                retention=retention, information_check=information_check, local_exchange=local_exchange, metadata=metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, default in DEFAULT_ARCHIVES.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, default=REPOSITORY / default,
                            help=f"archive directory (default {default}); skipped when absent")
    parser.add_argument("--output-dir", type=Path, help="fresh output directory (default diagnostics/canonical_scaling_exchange_<stamp>)")
    parser.add_argument("--bootstrap", type=int, default=2000, help="whole-seed bootstrap replicates")
    parser.add_argument("--seed", type=int, default=20261106, help="bootstrap seed")
    parser.add_argument("--retention-kappa", type=float, default=2.,
                        help="fixed concentration reference for the retention-to-reach model (default 2); not fitted")
    args = parser.parse_args(argv)
    if args.bootstrap < 100:
        parser.error("use at least 100 bootstrap replicates")
    if not math.isfinite(args.retention_kappa) or args.retention_kappa < 2:
        parser.error("retention-kappa must be finite and at least 2, as in the stated concentration model")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output_dir or REPOSITORY / "diagnostics" / f"canonical_scaling_exchange_{stamp}").resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output is nonempty; choose a fresh directory")
    archives = {name: getattr(args, name) for name in DEFAULT_ARCHIVES}
    result = run(output, archives, replicates=args.bootstrap, seed=args.seed, retention_kappa=args.retention_kappa)
    print(f"Report: {output / 'report.md'}")
    for s in result["slopes"]:
        if s.get("status") == "ok" and s["subset"] in ("all", "registered_front") and s["kind"] in ("primary", PRIMARY_KIND.get(s["experiment"], "")):
            print(f"{s['label']:13s} {s['section']:14s} {s['subset']:16s} slope V {s['slope_variance']:+.2f} "
                  f"[{s['slope_variance_lower']:+.2f}, {s['slope_variance_upper']:+.2f}]  slope I_c {s['slope_information']:+.2f}  KS {s['mean_ks']:.3f}")
    for s in result["secants"]:
        if s["comparison"] in ("front_ends", "front_regression"):
            print(f"exchange {s['comparison']:16s} {s['stability_axis']:9s} secant {s['paired_secant']:+.2f} "
                  f"[{s['paired_secant_lower']:+.2f}, {s['paired_secant_upper']:+.2f}]" +
                  (f"  law-implied {s['law_secant']:+.2f}  registered {s['registered_secant']:+.2f}" if s["comparison"] == "front_ends" and _finite(s.get("registered_secant")) else ""))
    if result["retention"]:
        for fit in result["retention"]["calibrations"]:
            print(f"retention {fit['measurement_set']}: {fit['spectra_available']}/{fit['planned_records']} spectra; "
                  f"{fit['n_calibration_seeds']} calibration seeds; log b={fit['log_b']}; whole-seed held-out predictions")
    if result["local_exchange"]:
        local = result["local_exchange"]
        finite_mean = sum(r["nested_exchange_status"] == "finite_interval" for r in local["contrasts"])
        finite_median = sum(r["nested_median_exchange_status"] == "finite_interval" for r in local["contrasts"])
        print(f"local exchange: {len(local['controls'])} controls, {len(local['contrasts'])} adjacent intervals; "
              f"finite all-planned mean intervals {finite_mean}; finite typical-network intervals {finite_median}")
        print(f"Local report: {output / 'local_exchange_report.md'}")


if __name__ == "__main__":
    main()
