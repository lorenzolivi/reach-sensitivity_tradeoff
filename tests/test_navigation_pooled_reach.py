"""Pooled algebra, paired streams, crash recovery and explicit endpoint imports."""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments import navigation_pooled_reach as probe
from rstlib.experiments import navigation_reach_endpoint as overlay
from rstlib.experiments import rnn_navigation_reach as runner
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments.navigation_audit_io import AuditJob
from tests.test_navigation_readout_comparison import state

ROOT = Path(__file__).resolve().parents[1]


def recipe():
    return dict(contract=probe.CONTRACT, rng_namespace=probe.RNG_NAMESPACE, input_dim=1,
        samples_per_block=16, fitting_blocks=3, total_fitting_samples=48, ridge=.0001,
        taus=[2., 4., 8.], threshold=.5, alpha=.05, primary_tau=4., test_replicates=3,
        test_samples=24, warmup_steps=8, history_steps=40, chunk_steps=7)


class PooledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = nav.shared._torch().get_num_threads()
        nav.shared._torch().set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        nav.shared._torch().set_num_threads(cls.threads)

    def measure(self, path, job=None, seed=123):
        return probe.run_probe(state(), recipe(), seed, job or AuditJob(path, {"test": 1}))

    def test_direct_concatenation_and_saved_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.measure(root)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["model_sha256_before"], result["model_sha256_after"])
            xs, ys = [], []
            # Independently reconstruct full fitting features from the declared
            # streams, without using the accumulated sufficient statistics.
            for stream in range(3):
                r = recipe()
                history = probe.stream_rng(r, 123, "fit", stream, 0).standard_normal((40, 1)).astype(np.float32)
                inputs = probe.stream_rng(r, 123, "fit", stream, 1).standard_normal((16, 1)).astype(np.float32)
                _, carry = probe._targets(history, r["taus"], np.zeros(3))
                y, _ = probe._targets(inputs, r["taus"], carry)
                s = state()
                _, hidden = probe._features(s, history[-8:], None, keep=False)
                x, _ = probe._features(s, inputs, hidden)
                xs.append(x); ys.append(y)
            x, y = np.concatenate(xs), np.concatenate(ys)
            penalty = np.eye(x.shape[1]) * 48 * .0001
            penalty[-1, -1] = 0
            expected = np.linalg.solve(x.T @ x + penalty, x.T @ y)
            with np.load(root / "readout_weights.npz") as z:
                np.testing.assert_allclose(z["weights"], expected, atol=1e-10)
            for stream in range(3):
                chunks = [np.load(root/n) for n in result["raw_chunks"] if n.startswith(f"test{stream:03d}_")]
                pred = np.concatenate([z["predictions"] for z in chunks])
                target = np.concatenate([z["targets"] for z in chunks])
                score = 1 - ((pred-target)**2).mean(0) / probe.kernel_reference_variances(r["taus"])
                np.testing.assert_allclose(score, result["evaluations"][stream]["scores"], atol=1e-12)
                for z in chunks: z.close()
            end = probe.endpoint(result)
            self.assertEqual(end["kernel_train_samples_per_fit"], 48)
            self.assertEqual(end["kernel_fit_replicates"], 1)
            self.assertEqual(len(end["reach_prefix"]["scores"]), 3)

    def test_fit_and_evaluation_crashes_and_terminal_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = self.measure(root / "expected")
            for role in ("fit", "test"):
                folder = root / role
                job = AuditJob(folder, {"test": 1})
                commit = job.commit
                def interrupt():
                    commit()
                    p = job.state.get("progress", {})
                    if p.get("role") == role and p.get("phase") == "score" and p.get("cursor") == 7:
                        raise InterruptedError("crash after committed chunk")
                job.commit = interrupt
                with self.assertRaises(InterruptedError): self.measure(folder, job)
                actual = self.measure(folder, AuditJob(folder, {"test": 1}, resume=True))
                self.assertEqual(actual, expected)
                with patch.object(probe, "_features", side_effect=AssertionError("repeated forward")):
                    self.assertEqual(self.measure(folder, AuditJob(folder, {"test": 1}, resume=True)), expected)

    def test_numerical_failure_is_terminal_and_identity_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(probe, "_features", side_effect=FloatingPointError("bad carry")):
                result = self.measure(tmp)
            self.assertEqual(result["status"], "numerical_failure")
            self.assertFalse(probe.endpoint(result)["kernel_numerical_resolved"])
            with patch.object(probe, "_features", side_effect=AssertionError("retry")):
                self.assertEqual(self.measure(tmp, AuditJob(tmp, {"test": 1}, resume=True)), result)
            with self.assertRaises(storage.IdentityMismatch):
                self.measure(tmp, AuditJob(tmp, {"test": 1}, resume=True), seed=124)

    def test_stream_pairing_roles_and_old_grid_invariance(self):
        r = recipe()
        a = probe.stream_rng(r, 123, "fit", 0, 0).normal(size=100)
        np.testing.assert_array_equal(a, probe.stream_rng(dict(r, taus=[2., 4.]), 123, "fit", 0, 0).normal(size=100))
        for seed, role, stream, part in [(124, "fit", 0, 0), (123, "test", 0, 0), (123, "fit", 1, 0), (123, "fit", 0, 1)]:
            self.assertFalse(np.array_equal(a, probe.stream_rng(r, seed, role, stream, part).normal(size=100)))

    def test_merge_preserves_original_and_failure_cannot_fall_back(self):
        original = dict(candidate_id="a", seed=123, origin_model_sha256="abc", beta=.2,
            gain_norm=.3, horizon=dict(status="right_censored", lower=3000),
            reach_prefix={"scores": ["old"]}, kernel_numerical_resolved=True)
        before = copy.deepcopy(original)
        result = dict(candidate_id="a", seed=123, status="numerical_failure",
                      model_sha256_before="abc", model_sha256_after="abc")
        merged = overlay.merge_record(original, result, {"archive": "new"})
        self.assertEqual(original, before)
        self.assertEqual(merged["original_reach"]["reach_prefix"], before["reach_prefix"])
        self.assertNotIn("reach_prefix", merged)
        self.assertFalse(merged["kernel_numerical_resolved"])
        self.assertEqual(merged["beta"], original["beta"])
        with self.assertRaises(storage.CheckpointIntegrityError):
            overlay.merge_record(original, dict(result, model_sha256_after="changed"), {})

    def test_validation_uses_same_instrument_and_terminal_job(self):
        class Journal:
            data = dict(timings={"kernel_seconds": 0.}, kernel_forward_steps=0)
        with tempfile.TemporaryDirectory() as tmp:
            s = dict(state(), seed=123)
            prefix = Path(tmp) / "network"
            expected = self.measure(Path(tmp) / "expected")
            score, horizon, details = overlay.validation_scan(s, recipe(), prefix, Journal(), {"test": 1})
            np.testing.assert_allclose(score, np.mean([r["scores"] for r in expected["evaluations"]], 0))
            self.assertEqual(details["pooled_endpoint"], probe.endpoint(expected))
            with patch.object(probe, "_features", side_effect=AssertionError("repeated forward")):
                score2, horizon2, details2 = overlay.validation_scan(s, recipe(), prefix, Journal(), {"test": 1})
            np.testing.assert_array_equal(score, score2)
            self.assertEqual(horizon, horizon2)


class LauncherTests(unittest.TestCase):
    def test_launchers_and_override_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "python"
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGS"\n'); fake.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("X_", "R_", "RST_"))}
            env.update(PYTHON=str(fake), RESULTS_DIR=str(root), ARGS=str(root / "args"),
                       X_NAV_STAGE="reach", DEVICE="cpu", FOREGROUND="1")
            for launcher in ("rst.sh", "plot_all.sh"):
                result = subprocess.run(["bash", str(ROOT / launcher), "exp2", "smoke"], env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                args = (root / "args").read_text()
                if launcher == "rst.sh":
                    self.assertIn("rstlib.experiments.rnn_navigation_reach", args)
                    self.assertIn("exp3_navigation_development_smoke/rnn", args)
                    self.assertIn("exp3_navigation_reach_smoke/rnn", args)
                else:
                    self.assertIn("--navigation-stage\nreach", args)
            for key, value in [("X_NAV_SET", "navigation.seed=1"), ("X_NAV_SCALING_SET", "test_samples=1")]:
                result = subprocess.run(["bash", str(ROOT / "rst.sh"), "exp2", "smoke"],
                    env={**env, key: value}, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)


class ImportTests(unittest.TestCase):
    def make_parent(self, root):
        from rstlib.profiles import load_profile
        cfg = nav.resolved_config(load_profile("smoke"))
        cfg["navigation"]["stage"] = "development"
        cfg["shared"]["hidden_size"] = 4
        model = state()["model"]
        records = [dict(candidate_id="k000_e000", seed=123, kappa_act=.00125, eta_G=.003,
            origin_model_sha256=nav.model_fingerprint(model), beta=.3,
            horizon=dict(status="right_censored", lower=12., upper=None))]
        manifest = dict(stage="development", status="complete", networks=records, planned_seeds=[123],
            source_hashes=nav.source_hashes(), bank_records_sha256=nav._digest(records),
            scientific_config_sha256=nav._digest(nav.scientific_config(cfg)))
        parent = root / "exp2_development_smoke/rnn"
        for name, value in [("resolved_config", cfg), ("bank_records", records),
                            ("network_manifest", manifest), ("source_hashes", nav.source_hashes())]:
            storage.atomic_write_json_gz(parent / f"{name}.json.gz", value)
        return parent, records

    def test_full_ledger_import_and_missing_row_receipt_model_and_raw_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, records = self.make_parent(root)
            out = root / "exp2_reach_smoke/rnn"
            original_bytes = {p.name: p.read_bytes() for p in parent.iterdir()}
            with patch.object(runner, "origin_payload", return_value=({}, {})), \
                 patch.object(runner, "restore_model", side_effect=lambda *args: state()["model"]):
                runner.run(parent, out, "smoke")
            request = dict(id=probe.CONTRACT, reviewed=True)
            merged, provenance, _, _ = overlay.load_endpoint(parent, out, "smoke", request=request, verify_chunks=True)
            self.assertEqual(merged[0]["beta"], .3)
            self.assertEqual(merged[0]["original_reach"]["horizon"], records[0]["horizon"])
            self.assertFalse(provenance["original_archive_rewritten"])
            self.assertEqual(original_bytes, {p.name: p.read_bytes() for p in parent.iterdir()})
            # Completed campaign resume may not reconstruct or forward a model.
            with patch.object(runner, "restore_model", side_effect=AssertionError("model on terminal resume")):
                runner.run(parent, out, "smoke", resume=True)
            result_path, summary_path = out / "results.json.gz", out / "summary.json.gz"
            measured = storage.read_json(result_path)
            summary = storage.read_json(summary_path)
            for mutation in ([], [dict(measured[0], model_sha256_after="bad")]):
                storage.atomic_write_json_gz(result_path, mutation)
                storage.atomic_write_json_gz(summary_path, dict(summary, results_sha256=nav._digest(mutation)))
                with self.assertRaises(storage.CheckpointIntegrityError):
                    overlay.load_endpoint(parent, out, "smoke")
            storage.atomic_write_json_gz(result_path, measured)
            storage.atomic_write_json_gz(summary_path, summary)
            with self.assertRaises(ValueError):
                overlay.load_endpoint(parent, out, "smoke", request=dict(id="wrong", reviewed=True))
            folder = out / "measurements/k000_e000_s123"
            chunk = folder / measured[0]["raw_chunks"][0]
            chunk.write_bytes(b"corrupted raw chunk")
            with self.assertRaises(storage.CheckpointIntegrityError):
                overlay.load_endpoint(parent, out, "smoke", verify_chunks=True)

    def test_unavailable_origin_kept_and_post_validation_amendment_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, records = self.make_parent(root)
            records[0]["origin_model_sha256"] = None
            manifest = storage.read_json(parent / "network_manifest.json.gz")
            manifest.update(networks=records, bank_records_sha256=nav._digest(records))
            storage.atomic_write_json_gz(parent / "network_manifest.json.gz", manifest)
            storage.atomic_write_json_gz(parent / "bank_records.json.gz", records)
            out = root / "exp2_reach_smoke/rnn"
            with patch.object(runner, "restore_model", side_effect=AssertionError("unavailable model")):
                result = runner.run(parent, out, "smoke")
            self.assertEqual(result["planned_origins"], 1)
            merged, _, cfg, _ = overlay.load_endpoint(parent, out, "smoke")
            self.assertFalse(merged[0]["kernel_numerical_resolved"])
            self.assertEqual(merged[0]["seed"], 123)
            storage.atomic_write_json_gz(root / "exp2_validation_smoke/rnn/network_manifest.json.gz",
                dict(stage="validation", networks=[dict(seed=nav.phase_seeds(cfg, "validation")[0])]))
            with self.assertRaisesRegex(ValueError, "already have an archive"):
                overlay.load_endpoint(parent, out, "smoke", prospective=True)


if __name__ == "__main__": unittest.main()
