"""Append-only held-out streams, frozen readouts, identity and crash recovery."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments import navigation_pooled_reach as pooled
from rstlib.experiments import navigation_precision as precision
from rstlib.experiments import rnn_navigation_precision as runner
from rstlib.experiments.navigation_audit_io import AuditJob
from tests.test_navigation_readout_comparison import state
from tests.test_navigation_pooled_reach import recipe

ROOT = Path(__file__).resolve().parents[1]


class PrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rstlib.experiments import rnn_navigation as nav
        cls.torch = nav.shared._torch()
        cls.threads = cls.torch.get_num_threads()
        cls.torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def original(self, folder, streams=3):
        original_recipe = recipe()
        original_recipe["test_replicates"] = streams
        original = pooled.run_probe(state(), original_recipe, 123, AuditJob(folder, {"original": 1}))
        with np.load(folder/"readout_weights.npz", allow_pickle=False) as z:
            weights = z["weights"]
        digest = storage._sha_file(folder/"readout_weights.npz")
        return original, weights, digest

    def extension(self, folder, original, weights, digest, job=None, total=6):
        extended = copy.deepcopy(original["recipe"])
        extended["test_replicates"] = total
        return precision.run_extension(state(), original, extended, weights, digest, 123,
            job or AuditJob(folder, {"precision": 1}))

    def test_exact_inheritance_no_fit_and_saved_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, weights, digest = self.original(root/"original")
            before = copy.deepcopy(original)
            original_files = {p.name: storage._sha_file(p) for p in (root/"original").glob("*.npz")}
            with patch.object(pooled, "ridge_weights", side_effect=AssertionError("precision refitted")):
                result = self.extension(root/"extension", original, weights, digest)
            self.assertEqual(original, before)
            self.assertEqual(result["evaluations"][:3], original["evaluations"])
            self.assertEqual(result["training_scores"], original["training_scores"])
            self.assertEqual(result["weights_sha256"], digest)
            self.assertEqual(result["model_sha256_before"], result["model_sha256_after"])
            self.assertEqual(result["readout_refits"], 0)
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertEqual(result["additional_stream_ids"], [3, 4, 5])
            self.assertFalse((root/"extension"/"readout_weights.npz").exists())
            self.assertEqual(original_files, {p.name: storage._sha_file(p) for p in (root/"original").glob("*.npz")})
            for stream in range(3, 6):
                files = [n for n in result["raw_chunks"] if n.startswith(f"test{stream:03d}_")]
                predictions, targets, inputs = [], [], []
                for name in files:
                    with np.load(root/"extension"/name, allow_pickle=False) as z:
                        predictions.append(z["predictions"]); targets.append(z["targets"]); inputs.append(z["inputs"])
                targets, predictions, inputs = map(np.concatenate, (targets, predictions, inputs))
                expected_inputs = pooled.stream_rng(original["recipe"], 123, "test", stream, 1).standard_normal(inputs.shape).astype(np.float32)
                np.testing.assert_array_equal(inputs, expected_inputs)
                expected = 1-((predictions-targets)**2).mean(0)/pooled.kernel_reference_variances(original["recipe"]["taus"])
                np.testing.assert_allclose(result["evaluations"][stream]["scores"], expected, atol=1e-13)
            reduced = pooled.endpoint(result)
            self.assertEqual(reduced["reach_precision"]["n_test_streams"], 6)

    def test_full_indices_start_at_eight_and_end_at_thirty_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, weights, digest = self.original(root/"original", streams=8)
            result = self.extension(root/"extension", original, weights, digest, total=32)
            self.assertEqual(result["evaluations"][:8], original["evaluations"])
            self.assertEqual([r["stream"] for r in result["evaluations"]], list(range(32)))
            self.assertTrue(all(int(n[4:7]) >= 8 for n in result["raw_chunks"]))
            self.assertTrue(any(n.startswith("test031_") for n in result["raw_chunks"]))

    def test_committed_warmup_and_score_crashes_resume_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, weights, digest = self.original(root/"original")
            expected = self.extension(root/"expected", original, weights, digest)
            for phase in ("warmup", "score"):
                folder = root/phase
                job = AuditJob(folder, {"precision": 1})
                commit = job.commit
                def interrupt():
                    commit()
                    p = job.state.get("progress", {})
                    if p.get("phase") == phase and p.get("cursor") == 7:
                        raise InterruptedError("simulated interrupted measurement")
                job.commit = interrupt
                with self.assertRaises(InterruptedError):
                    self.extension(folder, original, weights, digest, job)
                actual = self.extension(folder, original, weights, digest, AuditJob(folder, {"precision": 1}, resume=True))
                self.assertEqual(actual, expected)
                with patch.object(precision, "_features", side_effect=AssertionError("terminal replay")):
                    self.assertEqual(self.extension(folder, original, weights, digest,
                        AuditJob(folder, {"precision": 1}, resume=True)), expected)

    def test_numerical_failure_terminal_unknown_and_recipe_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, weights, digest = self.original(root/"original")
            folder = root/"failed"
            with patch.object(precision, "_features", side_effect=FloatingPointError("bad carry")):
                result = self.extension(folder, original, weights, digest)
            self.assertEqual(result["status"], "numerical_failure")
            self.assertFalse(pooled.endpoint(result)["kernel_numerical_resolved"])
            with patch.object(precision, "_features", side_effect=AssertionError("failure retried")):
                self.assertEqual(self.extension(folder, original, weights, digest,
                    AuditJob(folder, {"precision": 1}, resume=True)), result)
            with self.assertRaises(storage.IdentityMismatch):
                self.extension(folder, original, weights+1e-4, digest,
                    AuditJob(folder, {"precision": 1}, resume=True))
            changed = copy.deepcopy(original["recipe"])
            changed.update(test_replicates=6, ridge=.001)
            with self.assertRaises(storage.CheckpointIntegrityError):
                precision.run_extension(state(), original, changed, weights, digest, 123,
                                        AuditJob(root/"changed", {"precision": 1}))

    def test_parent_stream_and_model_identity_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, weights, digest = self.original(root/"original")
            for name, changed in [("missing", dict(original, evaluations=original["evaluations"][:-1])),
                                  ("model", dict(original, model_sha256_before="different"))]:
                with self.subTest(name=name), self.assertRaises(storage.CheckpointIntegrityError):
                    self.extension(root/name, changed, weights, digest)

    def test_counts_are_fixed_and_selection_retains_planned_failures(self):
        small = recipe()
        large = dict(small, test_replicates=8)
        self.assertEqual(precision.settings("smoke", small)["test_replicates"], 6)
        self.assertEqual(precision.settings("full", large)["test_replicates"], 32)
        with self.assertRaises(ValueError): precision.settings("full", small)
        seeds = [10, 20, 30]
        rows = [dict(candidate_id=f"k{k}_e{e}", seed=s, kappa_act=x, eta_G=y,
                     origin_model_sha256=None) for k,x in enumerate([.00125,.0025,.005])
                for e,y in enumerate([.003,.009,.081]) for s in seeds]
        chosen = runner.select_records(rows, {"planned_seeds": seeds}, "smoke")
        self.assertEqual([r["seed"] for r in chosen], seeds)
        self.assertTrue(all(r["kappa_act"] == .005 and r["eta_G"] == .003 for r in chosen))
        incomplete = [r for r in rows if not (r["kappa_act"] == .005 and r["eta_G"] == .003 and r["seed"] == seeds[0])]
        with self.assertRaises(ValueError): runner.select_records(incomplete, {"planned_seeds": seeds}, "smoke")


class PrecisionArchiveTests(unittest.TestCase):
    def test_real_smoke_plan_run_import_and_terminal_reuse(self):
        source = ROOT/"results/exp3_navigation_development_smoke/rnn"
        reach = ROOT/"results/exp3_navigation_reach_smoke/rnn"
        if not source.is_dir() or not reach.is_dir():
            self.skipTest("real smoke parents unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"precision"
            plan = runner.run(source, output, "smoke", reach_source=reach, plan_only=True)
            self.assertFalse(output.exists())
            self.assertEqual(len(plan["planned_origins"]), 3)
            self.assertEqual(plan["budget"]["total_forward_steps"], 3*3*(420+512))
            summary = runner.run(source, output, "smoke", reach_source=reach)
            self.assertEqual(summary["status_counts"], {"complete": 3})
            rows, provenance, _, _ = runner.load_precision(source, reach, output, "smoke", verify_chunks=True)
            self.assertEqual(len(rows), 3)
            self.assertEqual(provenance["recipe"]["test_replicates"], 6)
            before = {str(p.relative_to(output)): storage._sha_file(p) for p in output.rglob("*.npz")}
            with patch.object(runner, "restore_model", side_effect=AssertionError("terminal model reload")):
                resumed = runner.run(source, output, "smoke", reach_source=reach, resume=True)
            self.assertEqual(resumed["results_sha256"], summary["results_sha256"])
            self.assertEqual(before, {str(p.relative_to(output)): storage._sha_file(p) for p in output.rglob("*.npz")})
            moved = Path(tmp)/"renamed"/"precision"
            moved.parent.mkdir()
            output = output.rename(moved)
            relocated, _, _, _ = runner.load_precision(source, reach, output, "smoke", verify_chunks=True)
            self.assertEqual(relocated, rows)
            first = next((output/"measurements").iterdir())
            chunk = next(first.glob("test*.npz"))
            chunk.write_bytes(b"corrupt")
            with self.assertRaises(storage.CheckpointIntegrityError):
                runner.load_precision(source, reach, output, "smoke", verify_chunks=True)


if __name__ == "__main__":
    unittest.main()
