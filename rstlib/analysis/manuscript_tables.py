"""Format the numerical experimental tables at the precision used in the manuscript."""
import json
from pathlib import Path

from rstlib.core.decoupling_population import ALL_NEURONS


def _read(path):
    return json.loads(path.read_text())


def _number(value, decimals):
    return None if value is None else f"{value:.{decimals}f}"


def experiment_tables(decoupling_dir, maintenance_dir):
    """Return display cells, in manuscript column and row order, keyed by LaTeX label."""
    root = Path(decoupling_dir)
    if _read(root / "resolved_config.json").get("decoupling_population") == ALL_NEURONS:
        primary = _read(root / "summary.json")
        review = _read(root / "supplementary_summary.json")
    else:
        primary = _read(root / "all_neurons" / "summary.json")
        review = primary["review"]

    responses = {c["control_index"]: c["signed_gain"]["median"] for c in review["cells"]}
    motions = {c["control_index"]: c["metrics"] for c in review["fit_free"]["cells"]}
    path = []
    for cell in sorted(primary["cells"], key=lambda c: c["control"]):
        if cell["elapsed_updates"] != review["primary_time"] or cell["amplitude"] != review["amplitude"]:
            continue
        metrics = cell["metrics"]
        index = cell["control_index"]
        path.append([_number(cell["control"], 3), _number(metrics["beta_hat"]["mean"], 3),
                     _number(metrics["tau_q95"]["mean"], 0),
                     _number(metrics["empirical_tilt_information"]["mean"], 2),
                     _number(responses[index], 3), _number(motions[index]["absolute_mean_gain"]["median"], 3),
                     _number(motions[index]["w1_per_control"]["median"], 3)])

    summary = _read(Path(maintenance_dir) / "paper" / "manuscript_summary.json")
    frozen = summary["frozen_selection"]
    strategies = (("rsb", "Band"), ("fisher", "Fisher-only"))
    selection = []
    for candidate in sorted(frozen["candidates"], key=lambda c: c["control_value"]):
        selected = [label for key, label in strategies
                    if frozen.get(key) and frozen[key]["control_index"] == candidate["control_index"]]
        selection.append([_number(candidate["control_value"], 3), _number(candidate["beta"], 4),
                          _number(candidate["fisher_information"], 3), _number(candidate["steerability_lcb"], 4),
                          _number(candidate["task_score_selection"], 4), ", ".join(selected) or "---"])

    rates = summary["archived_success_rates"]
    joint = []
    for budget in ("primary", "secondary"):
        if budget not in rates:
            continue
        for key, label in (("rsb", "Band-selected"), ("fisher", "Fisher-selected")):
            outcome = rates[budget][key+"_on"]["joint_success"]
            bounds = outcome["confidence_interval"]
            interval = None
            if bounds is not None:
                endpoints = [str(int(v)) if v in (0, 1) else _number(v, 3) for v in bounds]
                interval = f"[{','.join(endpoints)}]"
            joint.append([budget.capitalize(), label, f"{outcome['successes']}/{outcome['planned']}",
                          str(outcome["unknown"]), interval])
    return {"tab:decoupling_path": path, "tab:exp2_selection": selection, "tab:exp2_joint": joint}


def navigation_tables(frozen, evaluation, achieved, front):
    """Format the four navigation tables using frozen requests and paired measurements."""
    from rstlib.analysis.navigation_reach_validation_figures import _labels

    request_name = {"comfortable": "Comfortable", "interior": "Interior",
                    "near_envelope": "Near-boundary", "infeasible": "Predicted unavailable"}
    requests = [[request_name[r["id"]], f"{r['minimum_horizon']:g}", _number(r["minimum_stability"], 2)]
                for r in frozen["requirements"]]
    outcomes = {(r["requirement_id"], r["selector"]): r for r in evaluation["attainment_table"]["rows"]}
    positives = {r["requirement_id"]: r["selected_label"] for r in achieved["contrasts"]}
    attainment = []
    for r in frozen["requirements"]:
        if r["kind"] == "infeasible":
            continue
        cells = [request_name[r["id"]], positives.get(r["id"])]
        for selector in ("band", "fisher", "reach"):
            result = outcomes.get((r["id"], selector))
            cells.append(f"{result['reach_stability_task_attained']}/{result['n_planned']}" if result else None)
        attainment.append(cells)

    def estimate_interval(value, bounds, digits, scale=1):
        if value is None or bounds is None or any(v is None for v in bounds):
            return None
        return f"{scale*value:.{digits}f} [{scale*bounds[0]:.{digits}f},{scale*bounds[1]:.{digits}f}]"

    contrasts = []
    for comparator in ("reach", "fisher"):
        for row in achieved["contrasts"]:
            if row["comparator"] != comparator:
                continue
            stability, response = row["stability_relative_difference"], row["gain_difference"]
            low, high = stability["mean_interval"]
            contrasts.append([row["selected_label"], comparator.capitalize() + "-only",
                              estimate_interval(low if low == high else None, stability["mean_confidence_interval"], 2, 100),
                              estimate_interval(response["mean_difference"], response["confidence_interval"], 4)])

    labels = _labels(front)
    rates = []
    for edge in front["front_contrasts"]:
        bounds = [edge["nested_median_exchange_lower"], edge["nested_median_exchange_upper"]]
        interval = "[" + ",".join(f"{float(x):.3f}" for x in bounds) + "]" if None not in bounds else None
        rates.append([labels[edge["first_control"]] + "→" + labels[edge["second_control"]],
                      _number(edge["median_per_seed_exchange"], 3), interval, _number(edge["median_model_reference"], 3)])
    return {"tab:exp3_navigation_requests": requests, "tab:exp3_validation_attainment": attainment,
            "tab:exp3_achieved_contrasts": contrasts, "tab:exp3_front_exchange_summary": rates}
