"""Truth-known, budget-matched Fisher estimator diagnostics, independent of Exp1.

Run ``python -m diagnostics.fisher_estimators --profile smoke``. Artifacts go to
a fresh ignored diagnostics/results_* directory. The report can be regenerated
without sampling via ``python -m rstlib.analysis.plot_fisher_estimators --run-dir DIR``.

The five-dimensional laws are exponential tilts of a truncated-Pareto log-time
law. Their Fisher matrices are sufficient-statistic covariances, not an imposed
beta scaling. Gaussian location/log-scale provides a separate reference family.
These controlled families test instruments, not the RNN-to-omega identification.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import itertools
import math
from pathlib import Path
import platform
import time

import numpy as np

from rstlib.core.front_instruments import (
    estimate_univariate_control_fisher,
    fit_psd_fisher_matrix,
    friedman_rafsky_divergence_1d,
    independent_score_cross_gram,
    univariate_density_score_fisher,
)
from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.core.measurement import spectral_fisher_varlog, truncated_pareto_fisher
from rstlib.core.tail_channel import tail_channel_consistency


@dataclass(frozen=True)
class Case:
    name: str
    family: str = "spectral"
    beta: float = 0.4
    width: float = 4.0
    alias_strength: float | None = None
    dependence_block: int = 1
    quantization_bins: int = 0
    center_multiplier: int = 1
    bandwidth_multiplier: float = 1.0

    @property
    def dimension(self) -> int:
        return 2 if self.family == "gaussian" else 5

    @property
    def bounds(self) -> tuple[float, float]:
        return (-6.0, 6.0) if self.family == "gaussian" else (0.0, self.width)


CASES = (
    Case("gaussian", family="gaussian"),
    Case("regular"),
    Case("edge", beta=0.03, width=10.0),
    Case("near_singular", alias_strength=0.08),
    Case("rank_deficient", alias_strength=0.0),
    Case("dependent", beta=0.03, width=10.0, dependence_block=8),
    Case("quantized", beta=0.03, width=10.0, quantization_bins=32),
    Case("unbalanced", center_multiplier=3),
    Case("undersmoothed", bandwidth_multiplier=0.6),
    Case("oversmoothed", bandwidth_multiplier=1.8),
)
METHODS = ("kde_cross", "kde_self", "fr_raw", "fr_projected")
REFERENCES = {
    "density": "https://doi.org/10.1103/PhysRevE.93.023301",
    "divergence": "https://doi.org/10.1109/LSP.2014.2378514",
    # Chain rule and data-processing (Loewner) inequality for Fisher information.
    "fisher_chain_rule": "https://doi.org/10.1109/18.669301",
}


def stable_seed(root: int, label: str) -> int:
    digest = hashlib.sha256(f"{root}:{label}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little")


def integrate(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.sum(0.5 * (values[..., 1:] + values[..., :-1]) * np.diff(grid), axis=-1)


def cumulative(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    increments = 0.5 * (values[..., 1:] + values[..., :-1]) * np.diff(grid)
    return np.concatenate([np.zeros((*values.shape[:-1], 1)), np.cumsum(increments, axis=-1)], axis=-1)


def features(case: Case, grid: np.ndarray) -> np.ndarray:
    if case.family == "gaussian":
        return np.asarray([grid, grid**2 - 1.0])
    z = 2.0 * grid / case.width - 1.0
    values = np.polynomial.legendre.legvander(z, 5).T[1:]
    values[0] = -grid
    if case.alias_strength is not None:
        values[4] = values[0] / case.width + case.alias_strength * values[4]
    return values


def density(case: Case, grid: np.ndarray, theta: np.ndarray) -> np.ndarray:
    if case.family == "gaussian":
        log_p = -0.5 * ((grid - theta[0]) / np.exp(theta[1]))**2
    else:
        log_p = -case.beta * grid + theta @ features(case, grid)
    p = np.exp(log_p - np.max(log_p))
    return p / integrate(p, grid)


def truth(case: Case, points: int = 8193) -> dict:
    grid = np.linspace(*case.bounds, points)
    p = density(case, grid, np.zeros(case.dimension))
    stats = features(case, grid)
    mean = integrate(stats * p, grid)
    scores = stats - mean[:, None]
    matrix = integrate(scores[:, None, :] * scores[None, :, :] * p, grid)
    latent = matrix.copy()
    if case.quantization_bins:
        edges = np.linspace(*case.bounds, case.quantization_bins + 1)
        masses = np.diff(np.interp(edges, grid, cumulative(p, grid)))
        derivatives = np.asarray([
            np.diff(np.interp(edges, grid, cumulative(p * score, grid)))
            for score in scores
        ])
        matrix = (derivatives / masses) @ derivatives.T
    return {"grid": grid, "density": p, "matrix": matrix, "latent_matrix": latent}


def sample(case: Case, grid: np.ndarray, p: np.ndarray, n: int, rng) -> np.ndarray:
    if case.dependence_block == 1:
        uniform = rng.random(n)
    else:
        # Each observation has a uniform marginal; blocks have shared dependence.
        count = math.ceil(n / case.dependence_block)
        anchors = np.repeat(rng.random(count), case.dependence_block)[:n]
        uniform = (anchors + rng.uniform(-0.01, 0.01, size=n)) % 1.0
    cdf = cumulative(p, grid)
    cdf /= cdf[-1]
    draws = np.interp(uniform, cdf, grid)
    if case.quantization_bins:
        lo, hi = case.bounds
        width = (hi - lo) / case.quantization_bins
        index = np.minimum(((draws - lo) / width).astype(int), case.quantization_bins - 1)
        draws = lo + (index + 0.5) * width
    return draws


def perturbations(case: Case, radius: float) -> tuple[np.ndarray, np.ndarray]:
    scales = np.ones(case.dimension)
    if case.family != "gaussian":
        scales[0] = 1.0 / case.width
    steps = radius * scales
    axes = np.eye(case.dimension)
    directions = [direction for axis in axes for direction in (-axis, axis)]
    directions.extend(
        sign * (axes[i] + axes[j]) / np.sqrt(2.0)
        for i in range(case.dimension) for j in range(i + 1, case.dimension)
        for sign in (-1.0, 1.0)
    )
    return steps, np.asarray(directions) * steps


def matrix_metrics(matrix: np.ndarray, reference: np.ndarray) -> dict:
    if not np.all(np.isfinite(matrix)):
        return {key: float("nan") for key in (
            "relative_error", "trace_relative_bias", "minimum_eigenvalue", "condition_number",
            "numerical_rank", "positive_definite", "logdet", "logdet_error", "rank_correct",
            "maximum_eigenvalue_relative_error",
        )}
    eig = np.linalg.eigvalsh(matrix)
    true_eig = np.linalg.eigvalsh(reference)
    threshold = max(float(np.max(np.abs(eig))), np.finfo(float).eps) * 1e-6
    true_threshold = float(np.max(np.abs(true_eig))) * 1e-6
    rank = int(np.count_nonzero(np.abs(eig) > threshold))
    positive = bool(np.all(eig > threshold))
    logdet = float(np.sum(np.log(eig))) if positive else float("nan")
    true_logdet = float(np.sum(np.log(true_eig))) if np.all(true_eig > true_threshold) else float("nan")
    return {
        "relative_error": float(np.linalg.norm(matrix - reference) / np.linalg.norm(reference)),
        "trace_relative_bias": float(np.trace(matrix - reference) / np.trace(reference)),
        "minimum_eigenvalue": float(eig[0]),
        "condition_number": float(eig[-1] / eig[0]) if positive else float("inf"),
        "numerical_rank": rank,
        "positive_definite": int(positive),
        "logdet": logdet,
        "logdet_error": logdet - true_logdet,
        "rank_correct": int(rank == np.count_nonzero(true_eig > true_threshold)),
        "maximum_eigenvalue_relative_error": (
            float(np.max(np.abs(eig - true_eig) / true_eig))
            if np.all(true_eig > true_threshold) else float("nan")
        ),
    }


def run_cell(case: Case, n: int, radius: float, *, replicas: int, grid_size: int, seed: int) -> dict:
    cell = f"{case.name}_n{n}_h{radius:g}"
    reference = truth(case)
    coarse = truth(case, 4097)
    quadrature_error = float(np.linalg.norm(reference["matrix"] - coarse["matrix"]) / np.linalg.norm(reference["matrix"]))
    steps, directions = perturbations(case, radius)
    grid = reference["grid"]
    densities = [reference["density"], *[density(case, grid, u) for u in directions]]
    # Match total evaluation draws, not per-law counts. KDE uses 11 settings in 5D.
    settings_kde = 1 + 2 * case.dimension
    n_fr = (n * settings_kde) // (case.center_multiplier + len(directions))
    if n_fr < 8:
        raise ValueError("sample budget leaves fewer than eight FR samples per bank/law")
    calibration_n = 8192
    calibration = sample(case, grid, reference["density"], calibration_n,
                         np.random.default_rng(stable_seed(seed, cell + ":calibration")))
    q25, q75 = np.quantile(calibration, [0.25, 0.75])
    scale = min(float(np.std(calibration, ddof=1)), float((q75 - q25) / 1.349))
    bandwidth = max(case.bandwidth_multiplier * 0.9 * scale * n**(-0.2),
                    1.5 * (case.bounds[1] - case.bounds[0]) / (grid_size - 1))
    alpha = case.center_multiplier / (case.center_multiplier + 1.0)
    minus = np.asarray(densities[1:1 + 2 * case.dimension:2])
    plus = np.asarray(densities[2:1 + 2 * case.dimension:2])
    exact_kde = univariate_density_score_fisher(grid, densities[0], minus, plus, steps)["matrix"]
    if case.quantization_bins:
        # Discrete observed-law HP divergence and score-Gram oracle.
        edges = np.linspace(*case.bounds, case.quantization_bins + 1)
        laws = [np.diff(np.interp(edges, grid, cumulative(p, grid))) for p in densities]
        derivatives = (np.sqrt(np.asarray(laws[2:1 + 2 * case.dimension:2]))
                       - np.sqrt(np.asarray(laws[1:1 + 2 * case.dimension:2]))) / (2 * steps[:, None])
        exact_kde = 4 * derivatives @ derivatives.T
        oracle_q = [float(np.sum((laws[0] - p)**2 / (alpha * laws[0] + (1-alpha) * p))) for p in laws[1:]]
    else:
        oracle_q = [float(integrate((densities[0] - p)**2 / (alpha * densities[0] + (1-alpha) * p), grid)) for p in densities[1:]]
    exact_fr = fit_psd_fisher_matrix(directions, oracle_q, allow_signed_responses=True)["unconstrained_matrix"]
    rows, responses, matrices = [], [], {method: [] for method in METHODS}
    for replica in range(replicas):
        rng = np.random.default_rng(stable_seed(seed, f"{cell}:replica{replica}"))
        banks = [[], []]
        for index, p in enumerate(densities):
            need_fr = n_fr * (case.center_multiplier if index == 0 else 1)
            size = max(n if index < settings_kde else 0, need_fr)
            for bank in banks:
                bank.append(sample(case, grid, p, size, rng))
        started = time.perf_counter()
        kde = [estimate_univariate_control_fisher(
            bank[0][:n], [bank[1 + 2*i][:n] for i in range(case.dimension)],
            [bank[2 + 2*i][:n] for i in range(case.dimension)], steps,
            bounds=case.bounds, grid_size=grid_size, bandwidth=bandwidth,
        ) for bank in banks]
        cross = independent_score_cross_gram(kde[0]["grid"], kde[0]["sqrt_density_derivatives"], kde[1]["sqrt_density_derivatives"])
        kde_time = time.perf_counter() - started
        started = time.perf_counter()
        center = np.concatenate([bank[0][:n_fr * case.center_multiplier] for bank in banks])
        estimates = [friedman_rafsky_divergence_1d(
            center, np.concatenate([bank[i][:n_fr] for bank in banks])
        ) for i in range(1, len(densities))]
        raw_fit = fit_psd_fisher_matrix(directions, [e["quadratic_response_raw"] for e in estimates], allow_signed_responses=True)
        projected_fit = fit_psd_fisher_matrix(directions, [e["quadratic_response"] for e in estimates])
        fr_time = time.perf_counter() - started
        values = {"kde_cross": cross["matrix"], "kde_self": cross["self_gram_mean"],
                  "fr_raw": raw_fit["unconstrained_matrix"], "fr_projected": projected_fit["matrix"]}
        ties = max(e["tie_fraction"] for e in estimates)
        for method, matrix in values.items():
            metrics = matrix_metrics(matrix, reference["matrix"])
            is_kde = method.startswith("kde")
            assumptions = case.quantization_bins == 0 and (is_kde or case.dependence_block == 1)
            rows.append({
                "cell": cell, "case": case.name, "samples_per_kde_bank_law": n,
                "radius": radius, "replica": replica, "method": method,
                **metrics, "seconds": kde_time if is_kde else fr_time,
                "evaluation_draws": 2*n*settings_kde if is_kde else 2*n_fr*(case.center_multiplier + len(directions)),
                "law_settings": settings_kde if is_kde else len(densities),
                "maximum_tie_fraction": ties if not is_kde else float("nan"),
                "negative_response_fraction": float(np.mean([e["quadratic_response_raw"] < 0 for e in estimates])) if not is_kde else float("nan"),
                "noise_correction": cross["relative_noise_correction"] if is_kde else raw_fit["psd_projection_relative_change"],
                "sampling_assumptions_valid": int(assumptions),
                "diagnostic_eligible": int(assumptions and bool(metrics["positive_definite"])
                    and metrics["condition_number"] < 1e8 and metrics["relative_error"] < 0.25
                    and metrics["rank_correct"] == 1
                    and metrics["maximum_eigenvalue_relative_error"] < 0.5
                    and (is_kde or ties == 0.0)),
            })
            matrices[method].append(matrix)
        for index, estimate in enumerate(estimates):
            responses.append({"cell": cell, "replica": replica, "direction": index,
                              "raw_response": estimate["quadratic_response_raw"],
                              "oracle_response": oracle_q[index], "sample_fraction": estimate["sample_fraction"],
                              "tie_fraction": estimate["tie_fraction"]})
    return {
        "rows": rows, "responses": responses,
        "arrays": {f"{cell}__{method}": np.asarray(values) for method, values in matrices.items()},
        "reference": {"cell": cell, "case": asdict(case), "n": n, "radius": radius,
                      "dimension": case.dimension, "bandwidth": bandwidth, "grid_size": grid_size,
                      "calibration_samples": calibration_n, "n_fr_per_bank_branch": n_fr,
                      "coordinate_steps": steps.tolist(), "sample_fraction": alpha,
                      "truth": reference["matrix"].tolist(), "latent_truth": reference["latent_matrix"].tolist(),
                      "truth_quadrature_relative_error": quadrature_error,
                      "oracle_kde_relative_error": matrix_metrics(exact_kde, reference["matrix"])["relative_error"],
                      "oracle_fr_relative_error": matrix_metrics(exact_fr, reference["matrix"])["relative_error"]},
    }


def scalar_controls(seed: int, replicas: int, n: int) -> list[dict]:
    rows = []
    for beta, width, replica in itertools.product((0.03, 0.4), (4.0, 10.0), range(replicas)):
        rng = np.random.default_rng(stable_seed(seed, f"scalar:{beta}:{width}:{replica}"))
        x = -np.log1p(-rng.random(n) * (-np.expm1(-beta * width))) / beta
        rows.append({"beta": beta, "log_width": width, "replica": replica,
                     "estimate": spectral_fisher_varlog(np.exp(x), 1.0),
                     "truth": truncated_pareto_fisher(beta, 1.0, float(np.exp(width))),
                     "canonical_ceiling": width**2 / 12.0, "n": n})
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--samples", type=int, nargs="+")
    parser.add_argument("--radii", type=float, nargs="+")
    parser.add_argument("--cases", nargs="+", choices=[case.name for case in CASES])
    parser.add_argument("--grid-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    args.replicates = args.replicates if args.replicates is not None else (12 if args.profile == "smoke" else 32)
    args.samples = args.samples or ([256, 1024] if args.profile == "smoke" else [256, 1024, 4096])
    args.radii = args.radii or ([0.12, 0.4] if args.profile == "smoke" else [0.08, 0.2, 0.4])
    args.cases = args.cases or [case.name for case in (CASES[:8] if args.profile == "smoke" else CASES)]
    if (args.replicates < 2 or min(args.samples) < 32 or args.grid_size < 32 or args.seed < 0
            or args.bootstrap < 100 or any(not 0.0 < h <= 0.5 for h in args.radii)):
        parser.error("need >=2 replicates, >=32 samples/grid points, >=100 bootstraps, radii in (0,0.5]")
    if any(len(values) != len(set(values)) for values in (args.samples, args.radii, args.cases)):
        parser.error("duplicate samples, radii or cases would duplicate measurements")
    if args.output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output_dir = Path(__file__).resolve().parents[1] / "results" / "fisher_diagnostics" / f"matrix_{args.profile}_{stamp}"
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Output directory is nonempty; choose a fresh directory. Reanalyze existing artifacts instead.")
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), root / "rstlib/core/front_instruments.py",
               root / "rstlib/core/measurement.py", root / "rstlib/core/tail_channel.py"]
    metadata = {**vars(args), "output_dir": str(output), "status": "running",
                "python": platform.python_version(), "numpy": np.__version__,
                "platform": platform.platform(), "machine": platform.machine(),
                "created_utc": datetime.now(timezone.utc).isoformat(), "references": REFERENCES,
                "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
                "scope": "Controlled estimator diagnostics only; no RNN identification or confirmatory scientific claim.",
                "budget": "Matched total evaluation draws (FR rounded down); separate KDE calibration cost logged per cell.",
                "uncertainty_unit": "Independent complete measurement banks; not individual correlated samples."}
    write_json(output / "run_metadata.json", metadata)
    rows, references, responses, arrays = [], [], [], {}
    selected = [case for case in CASES if case.name in args.cases]
    for index, (case, n, radius) in enumerate(itertools.product(selected, args.samples, args.radii), 1):
        result = run_cell(case, n, radius, replicas=args.replicates,
                          grid_size=args.grid_size, seed=args.seed)
        rows.extend(result["rows"])
        responses.extend(result["responses"])
        references.append(result["reference"])
        arrays.update(result["arrays"])
        print(f"[{index}/{len(selected)*len(args.samples)*len(args.radii)}] {result['reference']['cell']}", flush=True)
    write_csv(output / "estimates.csv", rows)
    write_csv(output / "divergence_responses.csv", responses)
    write_csv(output / "scalar_controls.csv", scalar_controls(args.seed, args.replicates, max(args.samples)))
    write_csv(output / "tail_channel_consistency.csv", tail_channel_consistency())
    write_json(output / "reference.json", {"cells": references})
    save_arrays(output / "matrices.npz", **arrays)
    metadata["status"] = "complete"
    write_json(output / "run_metadata.json", metadata)
    from rstlib.analysis.plot_fisher_estimators import analyze

    analyze(output, make_plot=not args.no_plot, bootstrap=args.bootstrap)
    print(f"Report: {output / 'report.md'}")


if __name__ == "__main__":
    main()
