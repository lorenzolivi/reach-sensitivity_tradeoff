import math
import unittest

from rstlib.experiments.controlled import (
    ControlledPoint,
    _fim_boundary_inference,
    _lyapunov_boundary_inference,
    _scalar_fisher_positive_control,
)


def _point(
    seed_index: int,
    beta_target: float,
    *,
    fim_logdet: float | None = None,
    lyapunov: float | None = None,
) -> ControlledPoint:
    beta_hat = beta_target + 0.001 * (seed_index - 1)
    return ControlledPoint(
        seed_index=seed_index,
        bank_seed=1000 + seed_index,
        beta_target=beta_target,
        beta_hat=beta_hat,
        beta_hat_gate=beta_hat,
        beta_error=abs(beta_hat - beta_target),
        fisher_stability=1.0,
        fisher_information=1.0,
        lambda_ratio=1.0,
        lambda_ratio_raw=1.0,
        effective_rank=10.0,
        horizon_h_n=10.0,
        log_horizon=math.log(10.0),
        base_final_loss=0.1,
        base_task_score=0.8,
        base_task_learned=True,
        beta_stationary=True,
        beta_stationarity_rel_span=0.01,
        control_fim_log_determinant=(
            float(fim_logdet) if fim_logdet is not None else float("nan")
        ),
        control_fim_resolved=fim_logdet is not None,
        lyapunov_exponent=(float(lyapunov) if lyapunov is not None else float("nan")),
        lyapunov_converged=lyapunov is not None,
        fim_rows=([{"quadratic_response": 0.1}] if fim_logdet is not None else []),
    )


class FisherBoundaryInferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = {
            "num_replicas": 3,
            "beta_min": 0.2,
            "beta_max": 0.4,
            "num_beta": 3,
            "fim_num_targets": 3,
            "min_effective_rank": 3.0,
            "beta_error_tol": 0.02,
            "fim_min_boundary_selection_probability": 0.9,
            "inference_bootstrap": 400,
            "inference_confidence": 0.95,
            "seed": 17,
        }

    def test_certifies_paired_lower_boundary(self) -> None:
        points = [
            _point(seed, beta, fim_logdet=2.0 - 3.0 * beta + 0.01 * seed)
            for seed in range(3)
            for beta in (0.2, 0.3, 0.4)
        ]
        result = _fim_boundary_inference(points, self.cfg)
        self.assertTrue(result["fixed_denominator_complete"])
        self.assertTrue(result["orientation_supported"])
        self.assertLess(result["slope_interval"][1], 0.0)
        self.assertEqual(result["boundary_selection_probability"], 1.0)

    def test_missing_seed_target_blocks_claim(self) -> None:
        points = [
            _point(seed, beta, fim_logdet=2.0 - 3.0 * beta)
            for seed in range(3)
            for beta in (0.2, 0.3, 0.4)
            if not (seed == 2 and beta == 0.3)
        ]
        result = _fim_boundary_inference(points, self.cfg)
        self.assertFalse(result["fixed_denominator_complete"])
        self.assertFalse(result["orientation_supported"])


class LyapunovBoundaryInferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = {
            "num_replicas": 4,
            "min_effective_rank": 3.0,
            "beta_error_tol": 0.02,
            "lyapunov_crossing_window": 0.25,
            "lyapunov_equivalence_margin": 0.05,
            "lyapunov_bootstrap": 400,
            "inference_confidence": 0.95,
            "seed": 23,
        }

    def test_certifies_paired_crossing_equivalence(self) -> None:
        points = []
        for seed in range(4):
            for beta in (0.85, 1.0, 1.15):
                exponent = 0.8 * (beta - 1.0) + 0.001 * (seed - 1.5)
                points.append(_point(seed, beta, lyapunov=exponent))
        result = _lyapunov_boundary_inference(points, self.cfg)
        self.assertTrue(result["fixed_denominator_complete"])
        self.assertTrue(result["orientation_valid"])
        self.assertTrue(result["equivalent"])

    def test_missing_seed_target_blocks_claim(self) -> None:
        points = [
            _point(seed, beta, lyapunov=0.8 * (beta - 1.0))
            for seed in range(4)
            for beta in (0.85, 1.0, 1.15)
            if not (seed == 3 and beta == 1.0)
        ]
        result = _lyapunov_boundary_inference(points, self.cfg)
        self.assertFalse(result["fixed_denominator_complete"])
        self.assertFalse(result["equivalent"])


class ScalarFisherPositiveControlTests(unittest.TestCase):
    def test_recovers_registered_finite_support_ceiling(self) -> None:
        cfg = {
            "scalar_fisher_positive_control_log_widths": [2.0, 4.0, 6.0],
            "scalar_fisher_positive_control_beta": 0.01,
            "scalar_fisher_positive_control_delta": 0.01,
            "scalar_fisher_positive_control_samples": 1024,
            "scalar_fisher_positive_control_repetitions": 2,
            "scalar_fisher_positive_control_max_relative_error": 0.5,
            "scalar_fisher_method": "kde",
        }
        rows = _scalar_fisher_positive_control(cfg, seed=101)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["passes"] for row in rows))
        self.assertTrue(all(row["ceiling_relative_error"] < 0.5 for row in rows))


if __name__ == "__main__":
    unittest.main()
