"""Audit provenance, terminality and external-chunk recovery; no training."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments import rnn_navigation_audit as audit


class AuditStorageTests(unittest.TestCase):
    def test_immutable_chunks_and_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            job = AuditJob(directory, {"run": 1})
            job.save_npz("first.npz", values=np.arange(5))
            job.state["cursor"] = 5
            job.commit()
            with self.assertRaisesRegex(ValueError, "overwrite"):
                job.save_npz("first.npz", values=np.arange(6))
            with self.assertRaises(ValueError):
                job.save_npz("../bad.npz", values=[1])
            with self.assertRaises(storage.IdentityMismatch):
                AuditJob(directory, {"run": 2}, resume=True)
            restored = AuditJob(directory, {"run": 1}, resume=True)
            self.assertEqual(restored.state["cursor"], 5)

    def test_raw_chunk_fallback_preserves_two_valid_generations(self):
        with tempfile.TemporaryDirectory() as directory:
            job = AuditJob(directory, {"run": 1})
            job.save_npz("first.npz", values=[1])
            job.state["cursor"] = 1
            job.commit()
            job.save_npz("second.npz", values=[2])
            job.state["cursor"] = 2
            job.commit()
            Path(directory, "second.npz").write_bytes(b"damaged raw chunk")
            restored = AuditJob(directory, {"run": 1}, resume=True)
            self.assertEqual(restored.state["cursor"], 1)
            self.assertTrue(restored.recovery["fallback"])
            self.assertEqual(len(list(Path(directory, "checkpoint/rejected").rglob("*.manifest.json.gz"))), 1)
            restored.save_npz("second.npz", values=[2.0000001])
            restored.state["cursor"] = 2
            restored.commit()
            newest = sorted(Path(directory, "checkpoint").glob("generation-*.bin.gz"))[-1]
            newest.write_bytes(b"damaged newest checkpoint")
            older = AuditJob(directory, {"run": 1}, resume=True)
            self.assertEqual(older.state["cursor"], 1)

    def test_terminal_failure_survives_corrupt_latest_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            job = AuditJob(directory, {"run": 1})
            job.state.update(identity_hash="scientific", cursor=1)
            job.commit()
            job.save_npz("numerical_failure.npz", values=[np.nan])
            job.state["result"] = dict(status="numerical_failure", exponent=None)
            job.commit()
            newest = sorted(Path(directory, "checkpoint").glob("generation-*.bin.gz"))[-1]
            newest.write_bytes(b"damaged")
            restored = AuditJob(directory, {"run": 1}, resume=True)
            self.assertEqual(restored.state["result"]["status"], "numerical_failure")
            self.assertTrue(restored.recovery["terminal_receipt"])
            with self.assertRaises(storage.CheckpointIntegrityError):
                AuditJob(directory, {"run": 2}, resume=True)

    def test_reach_terminal_and_orphan_failure_are_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            job = AuditJob(directory, {"run": 1})
            job.state["reach"] = dict(identity="measurement", status="numerical_failure",
                                      report=dict(status="numerical_failure"))
            job.commit()
            restored = AuditJob(directory, {"run": 1}, resume=True)
            self.assertEqual(restored.state["reach"]["status"], "numerical_failure")
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "numerical_failure.npz").write_bytes(b"forensic evidence")
            with self.assertRaisesRegex(storage.CheckpointIntegrityError, "failure evidence"):
                AuditJob(directory, {"run": 1}, resume=True)


class AuditContractTests(unittest.TestCase):
    def shared(self):
        return dict(kernel_taus=[3., 6., 12.], kernel_test_samples=256, kernel_test_replicates=3)

    def test_settings_and_representatives(self):
        defaults = audit.audit_settings("smoke", self.shared())
        self.assertEqual(defaults["primary_tau"], 6.)
        for overrides in ({"lyapunov_all": 1}, {"test_replicates": 1},
                          {"lyapunov_scored_steps": 32}, {"primary_tau": 3000},
                          {"reach_test_samples": 12}, {"made_up": 1}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                audit.audit_settings("smoke", self.shared(), overrides)
        rows = [dict(candidate_id=f"k{i}", seed=1, beta=i/10, origin_model_sha256="hash") for i in range(5)]
        self.assertEqual(audit.representative_keys(rows), {("k0",1),("k2",1),("k4",1)})

    def test_parent_output_never_overlap(self):
        with patch.object(audit, "verify_parent", side_effect=AssertionError("read parent too early")):
            for output in ("/tmp/audit-parent", "/tmp/audit-parent/output", "/tmp"):
                with self.assertRaisesRegex(ValueError, "separate"):
                    audit.run("/tmp/audit-parent", output, "smoke")

    def test_plan_does_not_import_torch_or_write_outputs(self):
        cfg = dict(shared=self.shared())
        rows = [dict(candidate_id="a", seed=1, beta=.4, origin_model_sha256="hash")]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            with patch.object(audit, "verify_parent", return_value=(cfg, {}, rows)), \
                 patch.object(audit.navigation.shared, "_torch", side_effect=AssertionError("planning loaded torch")):
                result = audit.run(Path(directory)/"parent", out, "smoke", plan_only=True)
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertFalse(out.exists())

    def test_precision_agreement_does_not_imply_convergence(self):
        first = dict(candidate_id="a", seed=1, phase="lyapunov_float32", status="measured",
                     converged=False, input_chunks=["canonical"], initial_tangent_sha256="same",
                     late_exponent=-.001, sign_resolution="unresolved")
        second = dict(first, phase="lyapunov_float64", late_exponent=-.00100001)
        row = audit.measurement_review([first,second], {"lyapunov_absolute_tolerance":1e-6})["precision_comparisons"][0]
        self.assertTrue(row["below_absolute_resolution_margin"])
        self.assertFalse(row["both_convergence_diagnostics_pass"])
        second["input_chunks"] = ["different"]
        with self.assertRaises(storage.CheckpointIntegrityError):
            audit.measurement_review([first,second], {"lyapunov_absolute_tolerance":1e-6})


if __name__ == "__main__":
    unittest.main()
