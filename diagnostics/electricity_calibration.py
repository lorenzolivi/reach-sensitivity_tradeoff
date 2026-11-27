"""Bounded Exp2 electricity learning curves, using development data only.

This is a prospective training-budget diagnostic, not a command comparison or
validation campaign. Measurement windows advance independent cloned learners;
the learning-curve trajectory itself advances only to the declared checkpoints.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from rstlib.core import rnn_holding as holding
from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response as response
from rstlib.experiments import rnn_response_electricity as electricity
from rstlib.profiles import apply_dataset, load_profile

CONTRACT = "electricity_training_budget_development_v1"
CHECKPOINTS = (64, 256, 512, 1024, 2048)
SEED = 70305001
SCOPE = ("Development-only training-budget diagnostic. Fixed scoring windows are paired "
         "across controls and training ages; neither windows nor ages are independent "
         "network replicates. No command nominations, no final calendar-test data, "
         "and no confirmatory conclusion.")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    return None if isinstance(value, float) and not np.isfinite(value) else value


def configured(data_path="data/electricity.npz"):
    request = load_profile("smoke")
    apply_dataset(request, "rnn_arm", "electricity")
    request["rnn_arm"].update(data_path=str(Path(data_path).resolve()), device="cpu",
        seed=SEED, selection_seeds=2, evaluation_batches=128, num_threads=1)
    cfg = electricity.resolved_config(request)
    n = len(cfg["control_values"]) * cfg["selection_seeds"]
    main = n * CHECKPOINTS[-1]
    measurement = n * len(CHECKPOINTS) * 2 * cfg["measurement_steps"]
    cfg.update(run_role="electricity_training_budget_development", diagnostic_contract=CONTRACT,
        training_checkpoints=list(CHECKPOINTS), scope=SCOPE,
        score_pairing="fixed seed+40000000 bank across controls/ages; different bank per network seed",
        nominal_score_examples_per_network=cfg["evaluation_batches"]*cfg["batch_size"],
        independent_network_seeds=holding.campaign_seeds(cfg, "fit"),
        measurement_clock="two cloned windows after each training checkpoint; original trajectory untouched",
        budget=dict(maximum_optimizer_updates=main+measurement,
                    by_stage=dict(learning_curves=main, cloned_measurements=measurement),
                    forward_only_scoring_not_counted=True, automatic_extension=False))
    return cfg


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {**electricity.source_hashes(),
            str(Path(__file__).resolve().relative_to(root)): electricity.file_hash(Path(__file__))}


def model_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state["model"].state_dict().items()):
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode()); digest.update(value.tobytes())
    return digest.hexdigest()


def render(rows, cfg, out):
    from rstlib.analysis.plotting import plt, save_png, DPI_COMPLEX
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    colors = plt.get_cmap("tab10")
    for index, eta in enumerate(cfg["control_values"]):
        for replica, seed in enumerate(cfg["independent_network_seeds"]):
            bank = [row for row in rows if row["control_index"] == index and row["seed"] == seed]
            if not bank:
                continue
            for ax, field in zip(axes, ("score_6h", "score_24h", "fitted_fisher_information")):
                values = [r[field] if r[field] is not None else np.nan for r in bank]
                ax.plot([r["training_updates"] for r in bank], values, marker="o",
                        color=colors(index), linestyle="-" if replica == 0 else "--",
                        label=f"eta={eta:g}" if replica == 0 else None)
    axes[0].axhline(cfg["task_min_score"], color=".4", linestyle=":", label="Provisional task threshold")
    axes[2].axhline(cfg["fisher_information_cap"], color=".4", linestyle=":", label="Provisional Fisher cap")
    for ax, title, ylabel in zip(axes, ("6-hour forecast", "24-hour forecast", "Post-measurement fitted Fisher"),
                                ("1 − MSE / training reference MSE", "1 − MSE / training reference MSE", "Fitted-law information")):
        ax.set(title=title, xlabel="Training updates before cloned measurement", ylabel=ylabel, xscale="log")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    fig.suptitle("Electricity development: two fit seeds per control; individual trajectories")
    save_png(fig, out/"electricity_training_budget.png", DPI_COMPLEX)


def run(cfg, output_dir):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(f"calibration requires a new output directory: {out}")
    hashes = source_hashes()
    out.mkdir(parents=True)
    write_json(out/"resolved_config.json", cfg)
    write_json(out/"source_hashes.json", hashes)
    write_json(out/"plan.json", dict(contract=CONTRACT, created_utc=datetime.now(timezone.utc).isoformat(),
        scope=SCOPE, checkpoints=cfg["training_checkpoints"], seeds=cfg["independent_network_seeds"],
        controls=cfg["control_values"], budget=cfg["budget"], final_test_used=False,
        thresholds_unchanged={key:cfg[key] for key in ("task_min_score", "fisher_information_cap", "steerability_floor")}))
    torch = shared._torch()
    torch.set_num_threads(cfg["num_threads"])
    device = shared._select_device("cpu")
    budget = shared.Budget(cfg)
    rows, failures = [], []
    networks = [dict(control_index=index, control_value=eta, replica=replica, seed=seed, status="not_started")
                for index, eta in enumerate(cfg["control_values"])
                for replica, seed in enumerate(cfg["independent_network_seeds"])]
    started = time.monotonic()

    def persist(status):
        write_csv(out/"learning_curves.csv", clean(rows))
        result = dict(status=status, diagnostic_contract=CONTRACT, scope=SCOPE, final_test_used=False,
            used_partitions=["train", "probe", "development"], networks=networks,
            failures=clean(failures), n_numerical_failures=len(failures),
            planned_measurement_points=len(networks)*len(cfg["training_checkpoints"]),
            completed_measurement_points=len(rows), completed_updates=budget.completed,
            attempted_updates=budget.attempted, reserved_updates=budget.used,
            maximum_updates=budget.maximum, wall_seconds=time.monotonic()-started,
            prepared_data_sha256=cfg["data_identity"]["prepared_sha256"],
            configuration_sha256=electricity.file_hash(out/"resolved_config.json"), source_hashes=hashes)
        write_json(out/"summary.json", result)
        return result

    persist("running")
    try:
        for network in networks:
            index, eta, seed = (network[k] for k in ("control_index", "control_value", "seed"))
            state = shared.new_state(cfg, device, eta, seed)
            prefix = out/"measurements"/f"c{index}_s{seed}"
            state.update(failure_prefix=prefix, training_context={"stage":"development_learning_curve"})
            network["status"] = "running"
            try:
                for checkpoint in cfg["training_checkpoints"]:
                    point_started = time.monotonic()
                    shared.train(state, checkpoint-state["step"], cfg, budget)
                    before = model_hash(state)
                    scores, raw = shared.score(state, cfg, seed+40000000)
                    path = out/"forecasts"/f"c{index}_s{seed}_t{checkpoint}.npz"
                    save_arrays(path, targets=raw[0], predictions=raw[1])
                    twin = shared.clone_state(state, cfg)
                    twin["training_context"] = {"stage":"cloned_development_measurement", "checkpoint":checkpoint}
                    measurement_prefix = prefix.with_name(prefix.name+f"_t{checkpoint}")
                    response.observe(twin, cfg, budget, measurement_prefix.with_name(measurement_prefix.name+"_early.npz"))
                    measured, _ = response.observe(twin, cfg, budget, measurement_prefix.with_name(measurement_prefix.name+"_late.npz"))
                    late_scores, late_raw = shared.score(twin, cfg, seed+40000000)
                    np.testing.assert_array_equal(raw[0], late_raw[0])
                    save_arrays(path.with_name(path.stem+"_post_measurement.npz"), targets=late_raw[0], predictions=late_raw[1])
                    if state["step"] != checkpoint or model_hash(state) != before:
                        raise RuntimeError("scoring or cloned measurement changed the learning-curve trajectory")
                    twin["cohort"] = twin["previous"].copy()
                    shared.save_checkpoint(state, out/"checkpoints"/f"c{index}_s{seed}_t{checkpoint}.pt.gz", cfg)
                    shared.save_checkpoint(twin, out/"checkpoints"/f"c{index}_s{seed}_t{checkpoint}_post_measurement.pt.gz", cfg)
                    row = dict(control_index=index, control_value=eta, replica=network["replica"], seed=seed,
                        training_updates=checkpoint, score_6h=float(scores[0]), score_24h=float(scores[1]),
                        score_bank_seed=seed+40000000, score_examples=len(raw[0]),
                        measurement_state_updates=twin["step"],
                        post_measurement_score_6h=float(late_scores[0]), post_measurement_score_24h=float(late_scores[1]),
                        beta_hat=measured["beta_hat"], fitted_fisher_information=measured["fitted_fisher_information"],
                        measurement_valid=measured["valid"], within_window_ks=measured["within_window_ks"],
                        wall_seconds=time.monotonic()-point_started)
                    rows.append(clean(row))
                    persist("running")
                    print(f"calibration control={eta:g} seed={seed} train={checkpoint} "
                          f"score6={scores[0]:.4f} score24={scores[1]:.4f} "
                          f"fisher={measured['fitted_fisher_information']:.4f} valid={measured['valid']}", flush=True)
                network["status"] = "complete"
            except shared.TrainingNumericsError as error:
                network["status"] = "numerical_failure"
                failures.append(dict(network, details=error.details))
                print(f"calibration numerical failure control={eta:g} seed={seed}; retained", flush=True)
            persist("running")
        if source_hashes() != hashes:
            raise RuntimeError("calibration sources changed during execution")
        result = persist("complete_with_failures" if failures else "complete")
        render(rows, cfg, out)
        lines = ["# Electricity training-budget development", "", SCOPE, "",
            f"Status: {result['status']}; completed {len(rows)}/{result['planned_measurement_points']} points; "
            f"numerical failures: {len(failures)}; optimizer updates: {budget.completed}/{budget.maximum}.",
            f"Elapsed computation: {result['wall_seconds']:.1f} seconds. PNG figure: 600 dpi.", "",
            "Forecast scores before measurement use fixed development windows. Spectra are measured on "
            "independent clones advanced by two measurement windows; post-measurement scores use exactly "
            "the same forecast targets. Original checkpoints and their optimizer states are retained.", "",
            "The task, Fisher and steerability thresholds were not changed. This diagnostic does not "
            "measure local response curves or nominate controllers. A subsequent declared fit-stage "
            "response measurement is required before a fresh command smoke."]
        (out/"report.md").write_text("\n".join(lines)+"\n")
        return result
    except BaseException:
        persist("interrupted_or_error")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=Path("data/electricity.npz"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    cfg = configured(args.data_path)
    if args.plan_only:
        print(json.dumps(clean(cfg), indent=2, sort_keys=True))
        return
    run(cfg, args.output_dir)


if __name__ == "__main__":
    main()
