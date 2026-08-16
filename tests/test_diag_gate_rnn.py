import unittest

import numpy as np

from rstlib.experiments.emergent import _build_free_gate_rnn, _estimate_model_beta
from rstlib.experiments.robustness_rnn import _complete_snapshot_pool, _measurement_offsets


try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - exercised only without torch
    torch = None


class PooledDisturbanceMeasurementTests(unittest.TestCase):
    def test_measurement_offsets_match_the_baseline_late_window(self) -> None:
        offsets = _measurement_offsets(24, 6)
        self.assertEqual(len(offsets), 6)
        self.assertEqual(offsets[0], 4)
        self.assertEqual(offsets[-1], 24)
        self.assertEqual(offsets, sorted(set(offsets)))

    def test_measurement_offsets_reject_an_underresolved_block(self) -> None:
        with self.assertRaises(ValueError):
            _measurement_offsets(4, 6)

    def test_incomplete_snapshot_window_is_not_silently_pooled(self) -> None:
        complete = [np.asarray([1.0, 2.0]) for _ in range(6)]
        pooled = _complete_snapshot_pool(
            complete, 6, context="unit-test pooled law"
        )
        self.assertEqual(pooled.size, 12)

        incomplete = list(complete)
        incomplete[2] = np.asarray([], dtype=float)
        with self.assertRaisesRegex(ValueError, "5/6 snapshots"):
            _complete_snapshot_pool(
                incomplete, 6, context="unit-test pooled law"
            )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class DynamicDiagGateTests(unittest.TestCase):
    def test_gates_depend_on_input_and_state(self) -> None:
        model = _build_free_gate_rnn(
            input_dim=3,
            hidden_size=12,
            recurrent_scale=0.7,
            gate_bias_spread=1.0,
            device=torch.device("cpu"),
            seed=17,
            gate_init="chrono",
            tau_init_max=40.0,
            gate_input_scale=0.2,
            gate_recurrent_scale=0.2,
        )
        zeros = torch.zeros(2, 8, 3)
        driven = torch.ones(2, 8, 3)
        history_only = driven.clone()
        history_only[:, -1, :] = 0.0
        with torch.no_grad():
            gates_zero = model.transport_diagnostics(zeros)["gates"]
            gates_driven = model.transport_diagnostics(driven)["gates"]
            gates_history = model.transport_diagnostics(history_only)["gates"]
        self.assertEqual(tuple(gates_zero.shape), (2, 8, 12))
        # At t=0 both trajectories have h_{t-1}=0, isolating W_s x_t.
        self.assertGreater(
            float(torch.max(torch.abs(gates_zero[:, 0] - gates_driven[:, 0]))),
            1.0e-6,
        )
        # At the final step both inputs are zero; their histories differ, isolating
        # the recurrent gate path U_s h_{t-1}.
        self.assertGreater(
            float(torch.max(torch.abs(gates_zero[:, -1] - gates_history[:, -1]))),
            1.0e-6,
        )
        self.assertTrue(hasattr(model, "w_gate"))
        self.assertTrue(hasattr(model, "u_gate"))

    def test_supplied_active_mask_is_reused_verbatim(self) -> None:
        model = _build_free_gate_rnn(
            input_dim=2,
            hidden_size=16,
            recurrent_scale=0.6,
            gate_bias_spread=1.0,
            device=torch.device("cpu"),
            seed=23,
            gate_init="chrono",
            tau_init_max=60.0,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-3)
        mask = np.zeros(16, dtype=bool)
        mask[[0, 2, 4, 6, 8, 10, 12, 14]] = True
        cfg = {
            "batch_size": 4,
            "sequence_length": 24,
            "gelr_probe_batch_size": 4,
            "gelr_probe_sequence_length": 24,
            "gelr_probe_seed": 101,
            "gelr_support": "configured",
            "gelr_active_floor": 0.5,
            "tau_min": 1.0,
            "tau_max": 200.0,
            "tail_fraction": 0.5,
            "beta_estimator": "truncated_tail_mle",
        }
        _, info = _estimate_model_beta(
            model,
            optimizer,
            3.0e-3,
            cfg,
            active_mask=mask,
            measure_optimizer=False,
        )
        np.testing.assert_array_equal(info["active_mask"], mask)
        np.testing.assert_array_equal(
            info["active_unit_indices"], np.flatnonzero(mask)
        )
        self.assertEqual(info["active_mask_source"], "frozen_checkpoint_mask")


if __name__ == "__main__":
    unittest.main()
