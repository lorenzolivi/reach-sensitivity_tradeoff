"""Paired input histories, exact gate rates and resumable frozen measurements."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments import navigation_window_diagnostic as diagnostic
from rstlib.experiments.emergent import _build_free_gate_rnn, _torch
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.rnn_navigation import model_fingerprint


class Interrupted(RuntimeError):
    pass


class InterruptingJob(AuditJob):
    def __init__(self, *args, interrupt_at=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.interrupt_at = interrupt_at

    def commit(self):
        super().commit()
        self.calls += 1
        if self.calls == self.interrupt_at:
            raise Interrupted("interruption after durable checkpoint")


class WindowDiagnosticTests(unittest.TestCase):
    def model(self, *, constant=False):
        torch = _torch()
        model = _build_free_gate_rnn(2, 6, .4, 1., "cpu", 31, tau_init_max=30.,
                                     gate_tau_max=1000.)
        if constant:
            with torch.no_grad():
                model.w_gate.zero_()
                model.u_gate.zero_()
        return model.eval().requires_grad_(False)

    def cfg(self):
        return dict(input_dim=2, tau_min=1., tau_max=1000., minimum_active_units=3,
                    beta_resolution_floor=.001, beta_fit_upper=10.,
                    family_ks_tolerance=.5, population_estimand="all_neurons")

    def settings(self, **updates):
        values = dict(probe_seed=17, trajectories=3, warmup_steps=[3, 19],
                      window_steps=[7, 17, 41], chunk_steps=6, checkpoint_chunks=2)
        values.update(updates)
        return values

    def run_check(self, directory, *, model=None, settings=None, seed=100, job=None):
        state = dict(model=model if model is not None else self.model(), device="cpu", seed=seed)
        return diagnostic.run_window_diagnostic(state, self.cfg(), settings or self.settings(),
            job if job is not None else AuditJob(directory, {"test": "window"}))

    def test_state_and_rate_map_matches_training_model_diagnostics(self):
        torch = _torch()
        model = self.model()
        recipe = diagnostic._settings(self.settings(), self.cfg())
        _, body = diagnostic.canonical_inputs(recipe)
        values = body[:13]
        hidden, sums = diagnostic._advance(model, torch.zeros(3, 6), values, scored=True)
        with torch.no_grad():
            expected = model.transport_diagnostics(torch.from_numpy(values.transpose(1, 0, 2)))
        np.testing.assert_array_equal(hidden.numpy(), expected["states"][:, -1].numpy())
        rates = -torch.log1p(-expected["gates"].double())
        np.testing.assert_allclose(sums, rates.sum(dim=1).numpy(), rtol=1e-15, atol=1e-15)

    def test_constant_gates_are_invariant_to_history_and_window(self):
        model = self.model(constant=True)
        expected = 1 / -_torch().log1p(-model.gate_from_logit(model.gate_logit).double()).numpy()
        with tempfile.TemporaryDirectory() as directory:
            report = self.run_check(directory, model=model)
            self.assertEqual(report["status"], "measured")
            self.assertEqual(report["optimizer_updates"], 0)
            self.assertEqual(len(report["spectra"]), 6)
            for row in report["spectra"]:
                with np.load(Path(directory) / row["raw_file"], allow_pickle=False) as raw:
                    np.testing.assert_allclose(raw["tau_by_trajectory"], np.tile(expected, (3, 1)), rtol=1e-14)
                self.assertEqual(row["trajectory_count"], 3)
            for contrast in report["contrasts"]:
                for item in contrast["differences"].values():
                    self.assertTrue(item["within_declared_margin"])
            json.dumps(report, allow_nan=False)

    def test_streams_are_common_across_network_seeds_and_nested_windows(self):
        first = diagnostic._settings(self.settings(), self.cfg())
        extended = diagnostic._settings(self.settings(window_steps=[7, 17, 41, 53], trajectories=4), self.cfg())
        history, body = diagnostic.canonical_inputs(first)
        next_history, next_body = diagnostic.canonical_inputs(extended)
        np.testing.assert_array_equal(history, next_history[:, :3])
        np.testing.assert_array_equal(body, next_body[:41, :3])
        with tempfile.TemporaryDirectory() as directory:
            a = self.run_check(Path(directory)/"first", seed=12)
            b = self.run_check(Path(directory)/"second", seed=9999)
        self.assertEqual(a, b)

    def test_equal_windows_use_paired_history_suffix_and_identical_inputs(self):
        settings = self.settings()
        recipe = diagnostic._settings(settings, self.cfg())
        history, body = diagnostic.canonical_inputs(recipe)
        observed = []
        advance = diagnostic._advance
        def record(model, hidden, values, *, scored):
            observed.append((scored, values.copy()))
            return advance(model, hidden, values, scored=scored)
        with tempfile.TemporaryDirectory() as directory, patch.object(diagnostic, "_advance", side_effect=record):
            report = self.run_check(directory)
        # Segment at the scored->warmup transition between the two conditions.
        split = next(i for i in range(1, len(observed)) if observed[i-1][0] and not observed[i][0])
        for segment, count in ((observed[:split], 3), (observed[split:], 19)):
            np.testing.assert_array_equal(np.concatenate([x for scored,x in segment if not scored]), history[-count:])
            np.testing.assert_array_equal(np.concatenate([x for scored,x in segment if scored]), body)
        self.assertEqual(len([c for c in report["contrasts"] if c["kind"] == "paired_warmup"]), 3)

    def test_real_compressed_checkpoints_resume_without_repeating_endpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = self.run_check(root/"full")
            interrupted = InterruptingJob(root/"resume", {"test": "window"}, interrupt_at=4)
            with self.assertRaises(Interrupted):
                self.run_check(root/"resume", job=interrupted)
            resumed = AuditJob(root/"resume", {"test": "window"}, resume=True)
            actual = self.run_check(root/"resume", job=resumed)
            self.assertEqual(expected, actual)
            terminal = AuditJob(root/"resume", {"test": "window"}, resume=True)
            with patch.object(diagnostic, "_advance", side_effect=AssertionError("terminal work repeated")):
                self.assertEqual(self.run_check(root/"resume", job=terminal), expected)

    def test_changed_recipe_or_weights_rejected_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            job = AuditJob(directory, {"test": "window"})
            self.run_check(directory, job=job)
            with self.assertRaises(storage.IdentityMismatch):
                self.run_check(directory, settings=self.settings(probe_seed=18), job=job)
            model = self.model()
            with _torch().no_grad():
                model.bias[0] += .01
            with self.assertRaises(storage.IdentityMismatch):
                self.run_check(directory, model=model, job=job)

    def test_failure_is_terminal_and_preserves_unavailable_status(self):
        with tempfile.TemporaryDirectory() as directory:
            job = AuditJob(directory, {"test": "window"})
            with patch.object(diagnostic, "_advance", side_effect=FloatingPointError("bad rates")):
                result = self.run_check(directory, job=job)
            self.assertEqual(result["status"], "numerical_failure")
            with np.load(Path(directory)/"numerical_failure.npz", allow_pickle=False) as raw:
                self.assertEqual(str(raw["reason"]), "bad rates")
                self.assertEqual(raw["hidden"].size, 0)
            resumed = AuditJob(directory, {"test": "window"}, resume=True)
            with patch.object(diagnostic, "_advance", side_effect=AssertionError("failure retried")):
                self.assertEqual(self.run_check(directory, job=resumed), result)
            json.dumps(result, allow_nan=False)

    def test_frozen_model_and_global_rng_unchanged(self):
        torch = _torch()
        model = self.model()
        before = model_fingerprint(model)
        torch_rng = torch.get_rng_state().clone()
        numpy_rng = np.random.get_state()
        with tempfile.TemporaryDirectory() as directory:
            self.run_check(directory, model=model)
        self.assertEqual(before, model_fingerprint(model))
        self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
        after = np.random.get_state()
        self.assertEqual(numpy_rng[0], after[0])
        np.testing.assert_array_equal(numpy_rng[1], after[1])
        self.assertEqual(numpy_rng[2:], after[2:])

    def test_invalid_settings_fail_before_measurement(self):
        for updates in ({"warmup_steps": [19, 3]}, {"window_steps": [7, 7]},
                        {"trajectories": 1}, {"probe_seed": True}, {"window_steps": [0, 3]}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                diagnostic._settings(self.settings(**updates), self.cfg())


if __name__ == "__main__":
    unittest.main()
