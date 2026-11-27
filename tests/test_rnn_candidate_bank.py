"""Measurement support and descriptive snapshot covariance checks."""

import unittest
import numpy as np
from rstlib.core.measurement import transport_time_constants
from rstlib.core.rnn_command import transport_numerical_support, snapshot_diagnostics
from rstlib.experiments import rnn_command as rnn
from rstlib.profiles import load_profile
from test_rnn_command import tiny_config


class BankResolutionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = rnn.resolved_config(tiny_config())

    def test_transport_envelope_contains_clipped_numerical_range(self):
        lo, hi = transport_numerical_support()
        gates = np.tile([0.0, 1.0, 0.9, 0.1], (3, 8, 1))
        tau = transport_time_constants(gates)
        self.assertTrue(((tau > lo) & (tau < hi)).all())
        self.assertLess(tau[2], 1.0)
        cfg = rnn.resolved_config(load_profile("full"))
        self.assertEqual((cfg["tau_min"], cfg["tau_max"]), (10.0, 120000.0))
        self.assertEqual(cfg["measurement_estimand"], "all_neuron_tail_interval")
        self.assertEqual(
            (cfg["actuator_tau_min"], cfg["actuator_tau_max"]), (1.0, 10000.0)
        )

    def test_invalid_or_ambiguous_support_is_refused(self):
        for change in (
            {"measurement_support": "declared", "measurement_tau_min": None},
            {"measurement_support": "transport_float64_envelope"},
            {"actuator_tau_min": 20000.0},
        ):
            config = tiny_config()
            config["rnn_arm"].update(change)
            with self.assertRaises(ValueError):
                rnn.resolved_config(config)

    def test_repeated_snapshots_do_not_create_independent_units(self):
        tau = np.tile(np.exp(np.linspace(0.1, 2.0, 128)), (4, 1))
        result, arrays = snapshot_diagnostics(tau, self.cfg)
        self.assertEqual(result["n_active_units"], 128)
        self.assertAlmostEqual(result["adjacent_snapshot_correlation"], 1.0)
        self.assertNotIn("n_eff_independent_units", result)
        self.assertEqual(arrays["log_tau_snapshot_covariance"].shape, (4, 4))
        more, _ = snapshot_diagnostics(np.tile(tau, (3, 1)), self.cfg)
        self.assertEqual(more["n_active_units"], 128)
        self.assertEqual(more["n_pooled_samples"], 3 * result["n_pooled_samples"])

    def test_orthogonal_snapshot_covariance_and_undefined_variance(self):
        # Four centered, mutually orthogonal rows, without Monte Carlo noise.
        signs = np.array(
            [[(-1.0) ** ((j >> i) & 1) for j in range(16)] for i in range(4)]
        )
        result, _ = snapshot_diagnostics(np.exp(2 + 0.1 * signs), self.cfg)
        self.assertEqual(result["n_active_units"], 16)
        self.assertAlmostEqual(result["adjacent_snapshot_correlation"], 0.0)
        result, _ = snapshot_diagnostics(np.ones((4, 16)) * 3, self.cfg)
        self.assertIsNone(result["adjacent_snapshot_correlation"])


class BankExecutionTests(unittest.TestCase):
    def test_measurement_support_does_not_change_actual_training(self):
        import torch

        torch.set_num_threads(1)
        config = tiny_config()
        cfg = rnn.resolved_config(config)
        config["rnn_arm"].update(
            measurement_support="transport_float64_envelope",
            measurement_tau_min=None,
            measurement_tau_max=None,
        )
        other = rnn.resolved_config(config)
        states = []
        for c in (cfg, other):
            state = rnn.new_state(c, "cpu", 0.003, 17)
            rnn.train(state, 3, c, rnn.Budget(c))
            states.append(state)
        for k, value in states[0]["model"].state_dict().items():
            self.assertTrue(torch.equal(value, states[1]["model"].state_dict()[k]))
        for key, state in states[0]["optimizer"].state_dict()["state"].items():
            for name, value in state.items():
                self.assertTrue(
                    torch.equal(
                        value, states[1]["optimizer"].state_dict()["state"][key][name]
                    )
                )
        self.assertTrue(
            torch.equal(
                states[0]["actuator"].generator.get_state(),
                states[1]["actuator"].generator.get_state(),
            )
        )


