"""Current-pilot measurement routing, provenance and terminal-work reuse."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments import rnn_navigation_measurement_check as check


def shared():
    return dict(input_dim=1, hidden_size=4, kernel_taus=[3., 6., 12.],
        kernel_train_samples=64, kernel_test_samples=512, kernel_test_replicates=3,
        kernel_history_steps=420, kernel_warmup_times=10., kernel_chunk_steps=128,
        kernel_ridge=.001, kernel_threshold=.5, task_design=dict(burnin_input_steps=300))


def records():
    return [dict(candidate_id=f"k{i:03d}_e{j:03d}", seed=17,
        kappa_act=kappa, eta_G=eta, origin_model_sha256="frozen")
        for i, kappa in enumerate([.00125, .0025, .005])
        for j, eta in enumerate([.003, .009, .027])]


class MeasurementPlanTests(unittest.TestCase):
    def test_defaults_preserve_probe_and_share_independent_streams(self):
        cfg = shared()
        settings = check.measurement_settings("smoke", cfg)
        self.assertEqual(settings["readout"]["train_samples"], [64, 256])
        self.assertEqual(settings["readout"]["warmup_input_steps"], 420)
        self.assertEqual(settings["readout"]["ridge"], cfg["kernel_ridge"])
        self.assertEqual(settings["readout"]["taus"], cfg["kernel_taus"])
        self.assertEqual(settings["spectrum"]["window_steps"], [8, 16, 32, 64])
        budget = check.forward_budget(settings, 3)
        self.assertEqual(budget["optimizer_updates"], 0)
        self.assertEqual(budget["per_checkpoint"]["readout_refits"], 6)
        self.assertEqual(budget["per_checkpoint"]["readout_forward_input_steps"], 6*420+3*256+3*512)

    def test_settings_reject_redefined_probe_and_bad_roles(self):
        invalid = [
            {"navigation.stage": "development"}, {"readout.ridge": .1},
            {"readout.taus": [4., 8.]}, {"readout.train_samples": [32, 256]},
            {"readout.train_samples": [64, 64]}, {"readout.test_samples": True},
            {"readout.test_samples": [128]}, {"readout.fitting_seeds": [1, 1]},
            {"readout.evaluation_seed": 911000101}, {"readout.alpha": 1.},
            {"spectrum.window_steps": [32, 16]}, {"spectrum.trajectories": 1},
        ]
        for override in invalid:
            with self.subTest(override=override), self.assertRaises(ValueError):
                check.measurement_settings("smoke", shared(), override)

    def test_representatives_use_physical_controls_and_keep_failed_origin(self):
        rows = records()
        rows[6]["origin_model_sha256"] = None
        selected = check.representative_records(rows)
        self.assertEqual([r["candidate_id"] for r in selected], ["k002_e000", "k001_e002", "k000_e002"])
        self.assertIsNone(selected[0]["origin_model_sha256"])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            check.representative_records([r for r in rows if r["candidate_id"] != "k001_e002"])
        with self.assertRaisesRegex(ValueError, "single-seed"):
            check.representative_records(rows + [dict(rows[0], seed=18)])

    def test_parent_output_cannot_overlap(self):
        with patch.object(check, "verify_parent", side_effect=AssertionError("read parent too early")):
            for output in ("/tmp/measurement-parent", "/tmp/measurement-parent/check", "/tmp"):
                with self.assertRaisesRegex(ValueError, "separate"):
                    check.run("/tmp/measurement-parent", output, "smoke")

    def test_plan_is_read_only_without_torch_or_checkpoint_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"out"
            with patch.object(check, "verify_parent", return_value=({"shared": shared()}, {}, records())), \
                 patch.object(check.navigation.shared, "_torch", side_effect=AssertionError("planning loaded torch")), \
                 patch.object(check, "origin_payload", side_effect=AssertionError("planning loaded model")):
                plan = check.run(Path(directory)/"parent", output, "smoke", plan_only=True)
            self.assertEqual(plan["planned_origins"], 3)
            self.assertEqual(plan["optimizer_updates"], 0)
            self.assertFalse(output.exists())

    def test_parent_integrity_errors_are_not_bypassed(self):
        with patch.object(check, "verify_parent", side_effect=storage.IdentityMismatch("source changed")):
            with self.assertRaises(storage.IdentityMismatch):
                check.run("/tmp/measurement-parent", "/tmp/measurement-output", "smoke", plan_only=True)

    def test_cli_routes_default_paths_and_json_settings(self):
        with patch.object(check, "run", return_value={}) as run:
            check.main(["--profile", "smoke", "--device", "cpu", "--plan-only",
                        "--set", "readout.test_samples=256"])
        run.assert_called_once_with(Path("results/exp2_pilot_smoke/rnn"),
            Path("results/exp2_measurement_smoke/rnn"), "smoke", device="cpu", resume=False,
            overrides={"readout.test_samples": 256}, plan_only=True)


class MeasurementArchiveTests(unittest.TestCase):
    def test_fresh_run_accepts_its_own_lock_ownership_record(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/"parent", Path(directory)/"output"
            source.mkdir()
            storage.atomic_write_json_gz(source/"network_manifest.json.gz", {})
            rows = [dict(row, origin_model_sha256=None) for row in records()]
            with patch.object(check, "verify_parent", return_value=({"shared": shared()}, {}, rows)), \
                 patch.object(check, "measurement_sources", return_value={}):
                result = check.run(source, output, "smoke", device="cpu")
            self.assertEqual(result["measurement_jobs"], 6)
            self.assertEqual(result["status_counts"], {"unavailable_parent_origin": 6})
            owner = storage.read_json(output/".measurement.lock.owner.json.gz")
            self.assertEqual(owner["status"], "released")

    def test_terminal_noop_preserves_result_without_resume_event(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = dict(stage="measurement", n=64)
            job = AuditJob(directory, identity)
            job.save_npz("scores.npz", values=np.arange(4))
            job.state["result"] = dict(status="complete", optimizer_updates=0)
            job.commit()
            result = check.completed_result(directory, identity)
            self.assertEqual(result["status"], "complete")
            self.assertFalse(Path(directory, "resume_events.json.gz").exists())
            with self.assertRaises(storage.CheckpointIntegrityError):
                check.completed_result(directory, dict(identity, n=256))
            Path(directory, "scores.npz").write_bytes(b"damaged")
            with self.assertRaises(storage.CheckpointIntegrityError):
                check.completed_result(directory, identity)

    def test_failed_terminal_is_reused_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            job = AuditJob(directory, {"run": 1})
            job.state["result"] = dict(status="numerical_failure", reason="nonfinite", optimizer_updates=0)
            job.commit()
            self.assertEqual(check.completed_result(directory, {"run": 1})["status"], "numerical_failure")

    def test_reference_readout_checks_exact_checkpoint_and_recipe(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            path = source/"measurements"/"a_s17_kernel.npz"
            path.parent.mkdir()
            cfg = shared()
            record = dict(candidate_id="a", seed=17, origin_model_sha256="model")
            arrays = dict(model_sha256=np.asarray("model"), train_samples=64, ridge=.001,
                          taus=np.array([3., 6., 12.]), readout_weights=np.zeros((5, 3)))
            np.savez_compressed(path, **arrays)
            ref = check.reference_readout(source, record, cfg)
            self.assertEqual(ref["weights"].shape, (5, 3))
            self.assertEqual(ref["source_sha256"], storage._sha_file(path))
            np.savez_compressed(path, **dict(arrays, model_sha256=np.asarray("different")))
            with self.assertRaises(storage.CheckpointIntegrityError):
                check.reference_readout(source, record, cfg)
            np.savez_compressed(path, **dict(arrays, readout_weights=np.zeros((3, 5, 3)), fit_replicates=3))
            with self.assertRaisesRegex(storage.CheckpointIntegrityError, "single-fit archive"):
                check.reference_readout(source, record, cfg)
            with self.assertRaisesRegex(ValueError, "single-fit archive"):
                check.measurement_settings("smoke", dict(cfg, kernel_fit_replicates=3))


if __name__ == "__main__":
    unittest.main()
