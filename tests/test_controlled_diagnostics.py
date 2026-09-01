import math
import unittest

from rstlib.experiments.controlled_diagnostics import conditional_diag_gate_lyapunov
from rstlib.experiments.emergent import _build_free_gate_rnn, _torch


class ControlledLyapunovTests(unittest.TestCase):
    def test_constant_gate_linearization_matches_closed_form(self) -> None:
        torch = _torch()
        model = _build_free_gate_rnn(
            input_dim=1,
            hidden_size=1,
            recurrent_scale=0.0,
            gate_bias_spread=1.0,
            device=torch.device("cpu"),
            seed=3,
            gate_init="gaussian",
            gate_input_scale=0.0,
            gate_recurrent_scale=0.0,
        )
        gate = 0.2
        recurrent_derivative = 0.5
        with torch.no_grad():
            model.w_in.zero_()
            model.w_rec.fill_(recurrent_derivative)
            model.bias.zero_()
            model.w_gate.zero_()
            model.u_gate.zero_()
            model.gate_logit.fill_(math.log(gate / (1.0 - gate)))
        estimate = conditional_diag_gate_lyapunov(
            model,
            {
                "lyapunov_trajectories": 2,
                "lyapunov_steps": 128,
                "lyapunov_washout": 16,
                "lyapunov_convergence_stride": 16,
                "lyapunov_convergence_tol": 1e-6,
            },
            seed=11,
        )
        expected = math.log(1.0 - gate + gate * recurrent_derivative)
        self.assertTrue(estimate["converged"])
        self.assertAlmostEqual(estimate["exponent"], expected, places=6)


if __name__ == "__main__":
    unittest.main()
