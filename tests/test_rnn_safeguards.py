"""Bounded-gate algebra, synthetic gradients and artifact fixtures; no RNN training."""

import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core.io_utils import save_arrays
from rstlib.core.measurement import transport_time_constants
from rstlib.core.rnn_command import (
    BOUNDED_TRAINING, gradient_diagnostics, transport_gate_floor, validate_training_safeguards,
)
from rstlib.core.rnn_holding import campaign_seeds
from rstlib.experiments import rnn_command as shared, rnn_response as campaign
from rstlib.experiments.emergent import _build_free_gate_rnn, _projected_adamw_neuron_rates
from rstlib.analysis.plot_rnn_response import training_safeguard_diagnostics, training_safeguard_report
from rstlib.profiles import load_profile


class SafeguardContractTests(unittest.TestCase):
    def test_current_profiles_and_budget_are_explicit(self):
        for profile in ("smoke", "full"):
            cfg = campaign.resolved_config(load_profile(profile))
            self.assertEqual(cfg["training_safeguard_contract"], BOUNDED_TRAINING)
            self.assertEqual(cfg["gradient_clip_max_norm"], 1e6)
            self.assertEqual(cfg["gate_tau_max"], 120000.)
            self.assertEqual(cfg["scientific_interpretation"], "offline_joint_review")
            if profile == "full":
                self.assertEqual(cfg["seed"], 602610050)
                self.assertEqual(cfg["budget"]["maximum_optimizer_updates"], 1783168)
                old = {**cfg, "seed": 502610020}
                self.assertGreater(min(campaign_seeds(cfg, "fit")), max(campaign_seeds(old, "validation")))

    def test_legacy_and_standalone_recipes_have_no_safeguards(self):
        from diagnostics.rnn_decoupling import configuration
        cfg = configuration()
        validate_training_safeguards(cfg)
        self.assertIsNone(cfg.get("gate_tau_max"))
        self.assertIsNone(cfg.get("gradient_clip_max_norm"))

    def test_invalid_or_undeclared_settings_are_refused(self):
        cfg = load_profile("smoke")["rnn_arm"]
        for key, value in (("gate_tau_max", 10000), ("gradient_clip_max_norm", 0),
                           ("gradient_clip_max_norm", np.inf), ("gate_boundary_fraction", 1),
                           ("training_safeguard_contract", "unregistered")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_training_safeguards({**cfg, key: value})
        with self.assertRaises(ValueError):
            validate_training_safeguards({"gradient_clip_max_norm": 1.})

    def test_floor_rounding_is_conservative(self):
        for cap in (20., 1e4, 120000., 1e8):
            floor = transport_gate_floor(cap)
            self.assertGreaterEqual(floor, -math.expm1(-1/cap))
            self.assertLessEqual(1/-math.log1p(-floor), cap)
        for cap in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                transport_gate_floor(cap)

    def test_raw_squared_mass_exposes_rare_but_dominant_clips(self):
        result = gradient_diagnostics([1., 1., 1e19], [1., 1., 1e-13])
        self.assertEqual(result["gradient_clipped_steps"], 1)
        self.assertLess(result["gradient_squared_norm_retained"], 1e-25)
        self.assertEqual(gradient_diagnostics([0.], [1.])["gradient_norm_max"], 0)


class BoundedGateTests(unittest.TestCase):
    def setUp(self):
        self.torch = shared._torch()
        self.torch.set_num_threads(1)

    def model(self, cap=None):
        return _build_free_gate_rnn(1, 3, .7, 1., "cpu", 8,
                                    tau_init_max=2., gate_tau_max=cap)

    def test_dynamic_gates_cannot_escape_cap_under_extreme_inputs(self):
        t = self.torch
        model = self.model(120000.)
        with t.no_grad():
            model.w_gate.fill_(-1e6)
            model.u_gate.fill_(-1e6)
            model.gate_logit.fill_(-1e6)
            gates = model.transport_diagnostics(t.ones(2, 4, 1))["gates"]
        self.assertTrue(bool((gates >= model.gate_floor).all()))
        tau = transport_time_constants(gates.numpy())
        self.assertTrue((tau <= 120000.).all())
        self.assertTrue((tau > 119999.).all())

    def test_bias_chart_round_trip_and_actuator_use_realized_gates(self):
        t = self.torch
        cfg = campaign.resolved_config(load_profile("smoke"))
        model = self.model(cfg["gate_tau_max"])
        gates = -t.expm1(-1/t.tensor([1., 100., 10000.]))
        with t.no_grad():
            model.gate_logit.copy_(model.gate_logit_from_gate(gates))
        t.testing.assert_close(model.gate_from_logit(model.gate_logit), gates)
        actuator = shared.new_actuator(model, {**cfg, "actuator_dt": 0.}, 0., 4)
        before = actuator.current_zeta
        np.testing.assert_allclose(before, -np.log([1.,100.,10000.]), atol=2e-6)
        actuator.pre_optimizer_step(0)
        actuator(0)
        np.testing.assert_allclose(actuator.current_zeta, before, atol=2e-6)
        with self.assertRaises(ValueError):
            model.gate_logit_from_gate(t.tensor([model.gate_floor]))

    def test_projection_matches_autograd_for_bounded_gate(self):
        t = self.torch
        model = self.model(20.)
        with t.no_grad():
            model.gate_logit.fill_(-3.)
        x = t.tensor([[[.3]]])
        diag = model._roll(x, "diagnostics", initial_state=t.tensor([[.2,-.1,.4]]))
        optimizer = t.optim.AdamW(model.parameters(), lr=.003)
        names = ("w_in", "w_rec", "bias", "w_gate", "u_gate", "gate_logit")
        params = [getattr(model, name) for name in names]
        for i, p in enumerate(params):
            optimizer.state[p] = dict(step=t.tensor(1.), exp_avg=t.zeros_like(p),
                                       exp_avg_sq=t.full_like(p, .001*(i+1)**2))
        measured, _, _ = _projected_adamw_neuron_rates(model, optimizer, diag, .003, 0)
        expected = []
        for neuron in range(3):
            jac = t.autograd.grad(diag["states"][0,0,neuron], params, retain_graph=True)
            denominator = sum(float((j*j).sum()) for j in jac)
            expected.append(sum(float((j*j).sum())*.003/(i+1+1e-8) for i,j in enumerate(jac))/denominator)
        np.testing.assert_allclose(measured, expected, rtol=2e-6)

    def test_unbounded_gate_and_initialization_are_unchanged(self):
        t = self.torch
        model = self.model()
        values = t.linspace(-30, 30, 30)
        self.assertTrue(t.equal(model.gate_from_logit(values), t.sigmoid(values)))
        bounded = self.model(120000.)
        t.testing.assert_close(bounded.gate_from_logit(bounded.gate_logit),
                               t.sigmoid(model.gate_logit), rtol=1e-6, atol=0)

    def test_rounded_floor_does_not_erase_the_small_gate_derivative(self):
        t = self.torch
        model = self.model(20.)
        with t.no_grad():
            model.gate_logit.fill_(-30.)
        diag = model.transport_diagnostics(t.zeros(1,1,1))
        self.assertTrue(bool((diag["gates"] == model.gate_floor).all()))
        derivative = t.autograd.grad(diag["gates"].sum(), model.gate_logit)[0]
        self.assertTrue(bool((derivative > 0).all()))
        t.testing.assert_close(diag["gate_derivatives"][0,0], derivative, rtol=2e-7, atol=0)


class GradientClipTests(unittest.TestCase):
    def setUp(self):
        self.torch = shared._torch()

    def parameter(self, values):
        p = self.torch.nn.Parameter(self.torch.zeros(len(values)))
        p.grad = self.torch.tensor(values, dtype=self.torch.float32)
        return p

    def test_no_attenuation_below_cap_including_large_gradients(self):
        p = self.parameter([1e-10, 1., -1e4, 1e5])
        before = p.grad.clone()
        result = shared._clip_finite_gradients([p], 1e6)
        self.assertEqual(result["scale"], 1.)
        self.assertTrue(self.torch.equal(before, p.grad))

    def test_global_scale_not_per_parameter_or_coordinate(self):
        p, q = self.parameter([3.]), self.parameter([4.])
        result = shared._clip_finite_gradients([p,q], 2.5)
        self.assertEqual(result["norm"], 5.)
        self.assertEqual(result["scale"], .5)
        self.assertEqual(float(p.grad), 1.5)
        self.assertEqual(float(q.grad), 2.)

    def test_huge_finite_gradients_and_adamw_stay_finite(self):
        t = self.torch
        p = self.parameter([2.55e19, -2e19, 1e18])
        before = p.grad.double().numpy()
        result = shared._clip_finite_gradients([p], 1e6)
        self.assertTrue(result["stable_norm_fallback"])
        self.assertAlmostEqual(result["norm"]/np.linalg.norm(before), 1., places=6)
        np.testing.assert_allclose(p.grad.numpy(), before*result["scale"], rtol=2e-7)
        self.assertLessEqual(float(t.linalg.vector_norm(p.grad)), 1e6*1.000001)
        # Optimizer-only arithmetic fixture, not an RNN training experiment.
        optimizer = t.optim.AdamW([p], lr=.003, foreach=True)
        optimizer.step()
        self.assertTrue(shared._all_finite([p, *optimizer.state[p].values()]))

    def test_nonfinite_is_not_repaired_and_zero_is_unchanged(self):
        for value in (float("nan"), float("inf")):
            with self.assertRaises(FloatingPointError):
                shared._clip_finite_gradients([self.parameter([value])], 1e6)
        p = self.parameter([0.,0.])
        self.assertEqual(shared._clip_finite_gradients([p], 1e6)["scale"], 1.)

    def test_clones_do_not_share_gradient_history(self):
        cfg = campaign.resolved_config(load_profile("smoke"))
        state = shared.new_state({**cfg, "hidden_size": 3}, "cpu", .003, 1)
        state["gradient_history"] = [(1, 2., 1., False)]
        clone = shared.clone_state(state, cfg)
        clone["gradient_history"].append((2, 4., 1., False))
        self.assertEqual(len(state["gradient_history"]), 1)
        self.assertEqual(len(clone["gradient_history"]), 2)


class SafeguardArtifactTests(unittest.TestCase):
    def test_real_training_loop_clips_before_adamw_on_scalar_fixture(self):
        t = shared._torch()
        cfg = campaign.resolved_config(load_profile("smoke"))
        cfg.update(adaptive_readouts=False, task_design={"burnin_input_steps": 0})

        class ScalarModel(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = t.nn.Parameter(t.zeros(1))
                self.gate_logit = t.nn.Parameter(t.zeros(1))

            def forward(self, x):
                return x*self.weight

        model = ScalarModel()
        optimizer = t.optim.AdamW(model.parameters(), lr=.003)
        # A callable stub avoids running any recurrent plant or actuator.
        class Actuator:
            eta_g = .003
            def pre_optimizer_step(self, step): pass
            def __call__(self, step): pass
        state = dict(model=model, optimizer=optimizer, actuator=Actuator(),
                     step=0, seed=4, device="cpu", gradient_history=[], origin_control=.003)
        seen = []
        original = optimizer.step
        def checked_step():
            seen.append(float(t.linalg.vector_norm(model.weight.grad)))
            original()
        with patch.object(shared, "batch", return_value=(t.ones(1,1,1), t.full((1,1,1), -1e10))), \
             patch.object(optimizer, "step", side_effect=checked_step):
            shared.train(state, 1, cfg, shared.Budget(cfg))
        self.assertLessEqual(seen[0], 1e6)
        self.assertGreater(state["gradient_history"][0][1], 1e10)
        self.assertLess(state["gradient_history"][0][2], 1.)
        self.assertEqual(state["step"], 1)

    def test_measurement_flushes_initial_history_without_losing_or_repeating_it(self):
        cfg = campaign.resolved_config(load_profile("smoke"))
        cfg["hidden_size"] = 2
        floor = transport_gate_floor(cfg["gate_tau_max"])
        actuator = SimpleNamespace(eta_g=.003, boundary_hit_fraction=0., reset_diagnostics=lambda: None)
        state = dict(model=SimpleNamespace(gate_floor=floor), actuator=actuator,
                     cohort=np.ones(2, bool), previous=np.ones(2, bool), step=1, seed=4,
                     origin_control=.003, gradient_history=[(1, 2., 1., False)])
        def fake_train(state, n, cfg, budget):
            for _ in range(n):
                state["step"] += 1
                state["gradient_history"].append((state["step"], 3., 1., False))
        arrays = dict(tau_all=np.full((4,2),20.), mask_population=np.ones(2,bool))
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(shared, "train", side_effect=fake_train), \
             patch.object(shared, "snapshot", return_value=(np.ones(2), np.ones(2), np.ones(2), {"optimizer_state_complete":True})), \
             patch.object(shared, "window_law", side_effect=lambda *args: ({"valid":True}, copy.deepcopy(arrays))):
            row, saved = shared.measure(state, cfg, None, Path(temp)/"first.npz")
            self.assertEqual(row["gradient_observed_steps"], 1+cfg["measurement_steps"])
            self.assertEqual(len(state["gradient_history"]), 0)
            row2, saved2 = shared.measure(state, cfg, None, Path(temp)/"second.npz")
            self.assertEqual(row2["gradient_observed_steps"], cfg["measurement_steps"])
            self.assertLess(saved["gradient_steps"][-1], saved2["gradient_steps"][0])

    def test_failure_preserves_pending_raw_norms_even_without_a_window(self):
        cfg = campaign.resolved_config(load_profile("smoke"))
        state = shared.new_state({**cfg, "hidden_size":3}, "cpu", .003, 4)
        state["gradient_history"] = [(1, 2e19, 5e-14, True)]
        with tempfile.TemporaryDirectory() as temp:
            state["failure_prefix"] = Path(temp)/"failed"
            with patch.object(shared, "save_checkpoint"), self.assertRaises(shared.TrainingNumericsError) as raised:
                shared._training_failure(state, "optimizer state or parameters", shared._torch().tensor(1.),
                                         cfg, shared.Budget(cfg), 0, 1)
            path = Path(raised.exception.details["gradient_history_path"])
            with np.load(path) as arrays:
                self.assertEqual(arrays["gradient_norms"].tolist(), [2e19])
                self.assertEqual(arrays["gradient_scales"].tolist(), [5e-14])

    def test_all_training_steps_and_boundary_mass_are_reported_offline(self):
        cfg = campaign.resolved_config(load_profile("smoke"))
        cfg["hidden_size"] = 4
        seed = campaign_seeds(cfg, "fit")[0]
        floor = transport_gate_floor(cfg["gate_tau_max"])
        ceiling = 1/-math.log1p(-floor)
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/"measurements"/"origin.npz"
            save_arrays(p, gradient_steps=np.array([1,2,3]), gradient_norms=np.array([2.,5e4,2e6]),
                gradient_scales=np.array([1.,1.,.5]), gradient_context=np.asarray(json.dumps({"stage":"origin"})),
                training_seed=np.asarray(seed), origin_control=np.asarray(.003),
                tau_all=np.array([[1.,20.,119000.,ceiling]]), mask_population=np.ones(4, bool),
                gate_tau_max=np.asarray(cfg["gate_tau_max"]), gate_floor=np.asarray(floor))
            result = training_safeguard_diagnostics(Path(temp), cfg)
            row = result["groups"][0]
            self.assertEqual(row["gradient_observed_steps"], 3)
            self.assertEqual(row["gradient_clipped_steps"], 1)
            self.assertEqual(row["near_fraction"], .5)
            self.assertEqual(row["ceiling_fraction"], .25)
            self.assertEqual(row["beyond_fraction"], 0)
            self.assertEqual(row["tail_fraction"], .75)
            self.assertIn("measurements/origin.npz", result["input_sha256"])
            self.assertIn("1e+06", "\n".join(training_safeguard_report(result)))
            self.assertEqual(training_safeguard_diagnostics(temp, {})["status"], "not_declared")

    def test_partial_failure_archives_are_counted_without_spectrum(self):
        cfg = campaign.resolved_config(load_profile("smoke"))
        with tempfile.TemporaryDirectory() as temp:
            save_arrays(Path(temp)/"failure.npz", gradient_steps=np.array([1]), gradient_norms=np.array([3.]),
                gradient_scales=np.array([1.]), gradient_context=np.asarray(json.dumps({"stage":"command"})),
                training_seed=np.asarray(10), origin_control=np.asarray(.003))
            row = training_safeguard_diagnostics(Path(temp), cfg)["groups"][0]
            self.assertEqual(row["gradient_observed_steps"], 1)
            self.assertIsNone(row["near_fraction"])

    def test_missing_gradient_history_is_not_a_zero_clipping_result(self):
        cfg = campaign.resolved_config(load_profile("smoke"))
        with tempfile.TemporaryDirectory() as temp:
            save_arrays(Path(temp)/"old.npz", tau_all=np.ones((4,64)))
            with self.assertRaisesRegex(ValueError, "missing declared gradient archive"):
                training_safeguard_diagnostics(Path(temp), cfg)


if __name__ == "__main__":
    unittest.main()
