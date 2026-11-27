"""Analytic tangent-channel, resume and saved-data checks on tiny frozen models."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.experiments import navigation_lyapunov_mechanism as mechanism
from rstlib.experiments import rnn_navigation_mechanism as campaign
from rstlib.analysis import navigation_mechanism as analysis
from rstlib.analysis.navigation_mechanism import summarize
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.core import navigation_storage as storage


class Interrupted(RuntimeError):
    pass


class MemoryJob:
    def __init__(self, directory, state=None, interrupt_at=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state = copy.deepcopy(state or {})
        self.saved = copy.deepcopy(self.state)
        self.commits = 0
        self.interrupt_at = interrupt_at

    def commit(self):
        self.commits += 1
        self.saved = copy.deepcopy(self.state)
        if self.commits == self.interrupt_at:
            raise Interrupted("after durable commit")

    def save_npz(self, name, **arrays):
        path = self.directory / name
        np.savez_compressed(path, **arrays)
        self.state.setdefault("_artifacts", {})[name] = hashlib.sha256(path.read_bytes()).hexdigest()


class MechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = mechanism.runtime.shared._torch()
        cls.threads = cls.torch.get_num_threads()
        cls.rng_state = cls.torch.get_rng_state()
        cls.torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_rng_state(cls.rng_state)
        cls.torch.set_num_threads(cls.threads)

    def model(self, rates=(.01, .02), driven=True):
        torch = self.torch
        rates = torch.tensor(rates, dtype=torch.float64)
        gates = -torch.expm1(-rates)
        width = len(rates)
        return SimpleNamespace(hidden_size=width, input_dim=1, gate_floor=0.,
            gate_logit=torch.logit(gates), w_gate=torch.zeros((width, 1), dtype=torch.float64),
            u_gate=torch.zeros((width, width), dtype=torch.float64),
            w_in=torch.full((width, 1), .2 if driven else 0., dtype=torch.float64),
            w_rec=torch.zeros((width, width), dtype=torch.float64), bias=torch.zeros(width, dtype=torch.float64))

    def settings(self, **overrides):
        return dict(dtype="float64", trajectories=3, tangent_orientations=2,
                    state_washout=7, tangent_warmup=11, scored_steps=128,
                    block_steps=16, chunk_steps=13, checkpoint_chunks=2,
                    absolute_tolerance=1e-8, relative_tolerance=.01, **overrides)

    def test_exact_jvp_decomposition_includes_gate_feedback_and_floor(self):
        torch = self.torch
        torch.manual_seed(914)
        model = self.model()
        model.gate_floor = .002
        model.w_rec[:] = torch.randn_like(model.w_rec) * .2
        model.u_gate[:] = torch.randn_like(model.u_gate) * .2
        model.w_gate[:] = .4
        hidden, current = torch.randn(3, 2, dtype=torch.float64), torch.randn(3, 1, dtype=torch.float64)
        tangent = torch.randn(4, 3, 2, 2, dtype=torch.float64)
        updated, gates, terms = mechanism.step_components(model, hidden, current, tangent)
        exact = sum(terms)
        for channel in range(4):
            for orientation in range(2):
                state, jvp = mechanism.runtime._diag_gate_step(model, hidden, current, tangent[channel, :, orientation])
                np.testing.assert_allclose(updated, state, atol=1e-15)
                np.testing.assert_allclose(exact[channel, :, orientation], jvp, atol=1e-15)
        def state_map(h):
            z = current @ model.w_gate.T + h @ model.u_gate.T + model.gate_logit
            gate = model.gate_floor + (1-model.gate_floor)*torch.sigmoid(z)
            proposal = torch.tanh(current @ model.w_in.T + h @ model.w_rec.T + model.bias)
            return (1-gate)*h + gate*proposal
        _, autodiff = torch.autograd.functional.jvp(state_map, hidden, tangent[0, :, 0])
        np.testing.assert_allclose(exact[0, :, 0], autodiff, rtol=1e-13, atol=1e-14)
        self.assertGreater(float(terms[2].abs().max()), 0.)

    def test_retention_baseline_matches_analytic_finite_time_and_all_channels(self):
        cfg, seed = self.settings(), 42
        rates = np.asarray([.01, .02])
        with tempfile.TemporaryDirectory() as tmp:
            result = mechanism.run_mechanism(self.model(), cfg, seed, MemoryJob(tmp))
            initial = np.stack([mechanism._rng(seed, 4096, i).standard_normal((2, 2)) for i in range(3)])
            initial /= np.linalg.norm(initial, axis=2, keepdims=True)
            initial = initial.astype(np.float32).astype(np.float64)
            a = cfg["tangent_warmup"] + cfg["scored_steps"]//2
            b = cfg["tangent_warmup"] + cfg["scored_steps"]
            expected = .5 * np.log(np.sum(initial**2*np.exp(-2*rates*b), axis=2) /
                                   np.sum(initial**2*np.exp(-2*rates*a), axis=2)) / (b-a)
            for name in mechanism.CHANNELS:
                np.testing.assert_allclose(result["channels"][name]["late_orientation_exponents"], expected, rtol=1e-12, atol=1e-14)
            self.assertAlmostEqual(result["full_minus_retention"]["mean"], 0.)
            self.assertGreater(result["localization"][0]["mass_on_slowest_neuron"], .5)
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertIn("diagnostic cocycles", result["interpretation"])
            json.dumps(result, allow_nan=False)

    def test_channel_states_share_drive_and_do_not_change_frozen_weights(self):
        model = self.model()
        model.w_rec[:] = .03
        model.u_gate[:] = .02
        before = {k: v.clone() for k, v in vars(model).items() if self.torch.is_tensor(v)}
        sizes = []
        step = mechanism.step_components
        def observe(model, hidden, current, tangent):
            sizes.append(tuple(hidden.shape))
            return step(model, hidden, current, tangent)
        with tempfile.TemporaryDirectory() as tmp, patch.object(mechanism, "step_components", side_effect=observe):
            result = mechanism.run_mechanism(model, self.settings(), 42, MemoryJob(tmp))
        self.assertEqual(set(sizes), {(3, 2)})
        for name, tensor in before.items():
            self.assertTrue(self.torch.equal(getattr(model, name), tensor))
        self.assertNotEqual(result["channels"]["full"]["late_exponent"], result["channels"]["retention"]["late_exponent"])

    def test_interrupted_run_resumes_exactly_on_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            full = MemoryJob(Path(tmp)/"full")
            expected = mechanism.run_mechanism(self.model(), self.settings(), 42, full)
            partial = MemoryJob(Path(tmp)/"resume", interrupt_at=6)
            with self.assertRaises(Interrupted):
                mechanism.run_mechanism(self.model(), self.settings(), 42, partial)
            resumed = MemoryJob(partial.directory, partial.saved)
            actual = mechanism.run_mechanism(self.model(), self.settings(), 42, resumed)
            self.assertEqual(expected, actual)
            np.testing.assert_array_equal(full.state["hidden"], resumed.state["hidden"])
            np.testing.assert_array_equal(full.state["tangent"], resumed.state["tangent"])

    def test_changed_settings_and_terminal_failures_are_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = MemoryJob(tmp)
            model = self.model()
            model.bias[0] = float("nan")
            result = mechanism.run_mechanism(model, self.settings(), 42, job)
            self.assertEqual(result["status"], "numerical_failure")
            with patch.object(mechanism, "step_components", side_effect=AssertionError("replayed failure")):
                self.assertEqual(result, mechanism.run_mechanism(model, self.settings(), 42, job))
            with self.assertRaisesRegex(ValueError, "settings changed"):
                mechanism.run_mechanism(self.model(), self.settings(), 42, job)
            cfg = self.settings()
            cfg["relative_tolerance"] = .02
            with self.assertRaisesRegex(ValueError, "settings changed"):
                mechanism.run_mechanism(model, cfg, 42, job)

    def test_all_convergence_checks_remain_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = mechanism.run_mechanism(self.model((.02, .02)), self.settings(), 42, MemoryJob(tmp))
        self.assertTrue(result["channels"]["full"]["converged"])
        self.assertTrue(result["channels"]["full"]["late_checks_pass"])
        self.assertIn("cumulative_doubling_drift", result["channels"]["full"]["convergence_checks"])

    def test_saved_statistics_cover_odd_late_windows(self):
        cfg = self.settings()
        cfg["scored_steps"] = 129
        with tempfile.TemporaryDirectory() as tmp:
            job = MemoryJob(tmp)
            result = mechanism.run_mechanism(self.model(), cfg, 42, job)
            self.assertEqual(result["matched_spectrum"]["window_start"], 64)
            self.assertEqual(result["matched_spectrum"]["window_stop"], 129)
            with self.assertRaisesRegex(ValueError, "cursor gap"):
                mechanism.summarize_chunks(tmp, job.state["score_chunks"][1:], result["settings"])

    def test_selection_is_physical_and_keeps_unavailable_seeds(self):
        records = [dict(candidate_id=f"k{k}_e{e}", kappa_act=k, eta_G=e, seed=s,
                        origin_model_sha256=None, beta_hat=10-k-e)
                   for k in (1, 2, 3) for e in (4, 5, 6) for s in range(10)]
        chosen = campaign.select_records(records)
        self.assertEqual(len(chosen), 9)
        self.assertEqual({r["seed"] for r in chosen}, {0, 5, 9})
        self.assertEqual({(r["kappa_act"], r["eta_G"]) for r in chosen}, {(1, 6), (2, 5), (3, 4)})
        self.assertTrue(all(r["origin_model_sha256"] is None for r in chosen))

    def test_saved_data_summary_does_not_infer_crossing_or_load_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            measured = mechanism.run_mechanism(self.model(), self.settings(), 42, MemoryJob(tmp))
        row = dict(measured, candidate_id="physical", seed=42, measurement_role="centre", kappa_act=.01, eta_G=.02)
        with patch.object(mechanism.runtime.shared, "_torch", side_effect=AssertionError("analysis loaded torch")):
            report = summarize([row])
        self.assertEqual(report["controls"][0]["full_negative_late_estimates"], 1)
        self.assertIn("Not automatically assessed", report["closure_status"])
        json.dumps(report, allow_nan=False)

    def test_campaign_analysis_verifies_terminal_chunks_without_forward_replay(self):
        fields = dict(candidate_id="tiny", seed=42, measurement_role="centre", kappa_act=.01, eta_G=.02)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            measurement = directory / "measurements" / "tiny_s42"
            identity = dict(test="mechanism", metadata=fields)
            job = AuditJob(measurement, identity)
            measured = mechanism.run_mechanism(self.model(), self.settings(), 42, job)
            rows = [dict(measured, **fields)]
            plan = dict(selected_origins=[fields])
            summary = dict(status="complete", results_sha256=analysis._digest(rows),
                           plan_sha256=analysis._digest(plan), identity_sha256=analysis._digest(identity))
            for name, payload in (("results", rows), ("plan", plan), ("mechanism_identity", identity), ("summary", summary)):
                storage.atomic_write_json_gz(directory / (name+".json.gz"), payload)
            with patch.object(mechanism.runtime.shared, "_torch", side_effect=AssertionError("forward replay")), \
                 patch.object(analysis, "_figure", return_value=None), patch.object(analysis, "_block_figure", return_value=None):
                paths = analysis.analyze_mechanism(directory, directory / "analysis")
                self.assertEqual(len(paths), 3)
                self.assertTrue(all(p.is_file() for p in paths))
                target = measurement / measured["score_chunks"][0]["name"]
                target.write_bytes(target.read_bytes()+b"corrupt")
                with self.assertRaisesRegex(storage.CheckpointIntegrityError, "artifact checksum"):
                    analysis.analyze_mechanism(directory, directory / "analysis")


if __name__ == "__main__":
    unittest.main()
