import unittest


from rstlib.experiments.emergent import _build_free_gate_rnn


try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - exercised only without torch
    torch = None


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


if __name__ == "__main__":
    unittest.main()
