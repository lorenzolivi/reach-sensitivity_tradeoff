"""Tiny frozen-network and archive tests; no network is trained."""
import copy
import os
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_artifacts import scientific_config
from rstlib.experiments import rnn_navigation_lyapunov_extension as extension
from rstlib.experiments import navigation_audit_lyapunov as engine
from rstlib.experiments.navigation_audit_io import AuditJob


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = extension.navigation.shared._torch()
        cls.threads = cls.torch.get_num_threads()
        cls.rng = extension.navigation._rng_state()
        cls.torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        extension.navigation._restore_rng(cls.rng)
        cls.torch.set_num_threads(cls.threads)

    def model(self):
        torch = self.torch
        class Frozen(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden_size, self.input_dim, self.gate_floor = 2, 1, 0.
                gates = -torch.expm1(-torch.tensor([.02, .02], dtype=torch.float64))
                tensors = dict(gate_logit=torch.logit(gates), w_gate=torch.zeros((2, 1), dtype=torch.float64),
                    u_gate=torch.zeros((2, 2), dtype=torch.float64), w_in=torch.full((2, 1), .2, dtype=torch.float64),
                    w_rec=torch.zeros((2, 2), dtype=torch.float64), bias=torch.zeros(2, dtype=torch.float64))
                for name, value in tensors.items():
                    self.register_buffer(name, value)
        return Frozen()

    def recipe(self, **updates):
        result = dict(dtype="float64", trajectories=2, tangent_orientations=2,
            state_washout=3, tangent_warmup=5, scored_steps=32, block_steps=8,
            chunk_steps=7, checkpoint_chunks=2, absolute_tolerance=1e-6,
            relative_tolerance=.05, sign_margin=1e-6, checkpoints=[8, 16, 32])
        result.update(updates)
        return result

    def protocol(self, **updates):
        result = dict(contract=extension.CONTRACT, phase="development_calibration",
            measurement=self.recipe(), selection=dict(candidate_ids="all", paired_seeds="all"),
            validation_selection=dict(candidate_ids="all", paired_seeds="all"),
            closure=dict(bootstrap_replicates=20))
        result.update(updates)
        return result

    def parent(self, directory, *, stage="development", seeds=(11, 12), unavailable=False):
        directory.mkdir(parents=True)
        recipe = self.recipe()
        nav = dict(lyapunov_trajectories=recipe["trajectories"], long_lyapunov_orientations=recipe["tangent_orientations"])
        for key in ("state_washout", "tangent_warmup", "scored_steps", "block_steps", "chunk_steps",
                    "checkpoint_chunks", "absolute_tolerance", "relative_tolerance", "sign_margin"):
            nav["long_lyapunov_" + key] = recipe[key]
        cfg = dict(profile="smoke", navigation=nav, shared=dict(hidden_size=2, tau_min=1., tau_max=100.,
            minimum_active_units=1, beta_resolution_floor=.02, beta_fit_upper=3., family_ks_tolerance=1.))
        model_hash = extension.navigation.model_fingerprint(self.model())
        rows = [dict(candidate_id=c, seed=s, kappa_act=k, eta_G=e,
                     origin_model_sha256=None if unavailable else model_hash, status="complete")
                for c, k, e in (("a", .1, .2), ("b", .2, .4)) for s in seeds]
        manifest = dict(contract="test_saved_origin", stage=stage, planned_seeds=list(seeds), device="cpu",
            status="complete", scientific_config_sha256=extension.navigation._digest(scientific_config(cfg)),
            source_hashes=extension.navigation.source_hashes(), bank_records_sha256=extension.navigation._digest(rows),
            frozen_sha256=None, networks=rows)
        if stage == "validation":
            frozen = dict(payload={"test": "frozen"})
            frozen["sha256"] = extension.navigation._digest(frozen["payload"])
            manifest["frozen_sha256"] = frozen["sha256"]
            storage.atomic_write_json_gz(directory / "frozen_navigation.json.gz", frozen)
        for name, value in (("resolved_config", cfg), ("network_manifest", manifest),
                            ("bank_records", rows), ("source_hashes", manifest["source_hashes"])):
            storage.atomic_write_json_gz(directory / f"{name}.json.gz", value)
        for row in rows:
            name = f"{row['candidate_id']}_s{row['seed']}"
            payload = dict(identity=manifest, records=[row])
            storage.atomic_write_json_gz(directory / "checkpoints" / "terminal" / f"{name}.json.gz",
                                         dict(payload=payload, sha256=extension.navigation._digest(payload)))
            if not unavailable:
                folder = directory / "checkpoints" / "origins" / name
                folder.mkdir(parents=True)
                storage.atomic_write_json_gz(folder / "identity.json.gz", {})
                storage.atomic_write_json_gz(folder / "generation-000000000001.manifest.json.gz", {})
        return cfg, manifest, rows

    def run_tiny(self, source, output, protocol=None, **kwargs):
        with ExitStack() as stack:
            stack.enter_context(patch.object(extension, "origin_payload", return_value=({}, {"manifest_sha256": "tiny"})))
            stack.enter_context(patch.object(extension, "restore_model", side_effect=lambda *args: self.model()))
            # Any accidental optimizer construction would fail this forward-only test.
            stack.enter_context(patch.object(self.torch.optim, "AdamW", side_effect=AssertionError("training forbidden")))
            return extension.run(source, output, "smoke", protocol=protocol or self.protocol(), **kwargs)

    def test_settings_reject_coercion_and_unknown_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _, _ = self.parent(Path(tmp)/"parent")
            for bad in ({"trajectories": 2.5}, {"tangent_orientations": True}, {"block_steps": 32},
                        {"trajectories": 1}, {"unknown": 5}, {"checkpoints": [1.2]}):
                protocol = self.protocol(measurement=dict(self.recipe(), **bad))
                with self.assertRaises(ValueError):
                    extension.normalize_protocol(protocol, cfg)
            normalized, recipe = extension.normalize_protocol(self.protocol(), cfg)
            self.assertEqual(recipe, engine._settings(recipe))
            self.assertEqual(normalized["closure"]["confidence_level"], .95)

    def test_selection_retains_failures_and_requires_paired_ledger(self):
        rows = [dict(candidate_id=c, seed=s, status="numerical_failure") for c in ("a", "b") for s in (1, 2)]
        self.assertEqual(extension.select_records(rows, dict(candidate_ids="all", paired_seeds="all")), rows)
        with self.assertRaises(ValueError):
            extension.select_records(rows[:-1], dict(candidate_ids="all", paired_seeds="all"))
        with self.assertRaises(storage.CheckpointIntegrityError):
            extension.select_records(rows + [rows[0]], dict(candidate_ids="all", paired_seeds="all"))

    def test_plan_only_checks_archives_without_loading_torch_or_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/"parent", Path(tmp)/"child"
            self.parent(source)
            with patch.object(extension.navigation.shared, "_torch", side_effect=AssertionError("plan invoked torch")):
                plan = extension.run(source, output, "smoke", protocol=self.protocol(), plan_only=True)
            self.assertFalse(output.exists())
            self.assertEqual(plan["planned_origins"], 4)
            self.assertEqual(plan["optimizer_updates"], 0)
            self.assertEqual(plan["budget"]["executed_state_steps"], 4*2*2*(3+5+32))
            self.assertEqual(plan["budget"]["tangent_steps"], plan["budget"]["executed_state_steps"])

    def test_cpu_budget_is_operational_and_plan_does_not_initialize_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/"parent", Path(tmp)/"child"
            self.parent(source)
            with patch.object(extension.navigation.shared, "_torch", side_effect=AssertionError("plan invoked torch")):
                one = extension.run(source, output, "smoke", protocol=self.protocol(), plan_only=True)
                two = extension.run(source, output, "smoke", protocol=self.protocol(), cpu_threads=2, plan_only=True)
            self.assertEqual(two["execution"]["cpu_threads"], 2)
            self.assertEqual(one["protocol"], two["protocol"])
            self.assertEqual(one["protocol_sha256"], two["protocol_sha256"])
            self.assertEqual(one["recipe"], two["recipe"])
            self.assertFalse(output.exists())

    def test_invalid_cpu_budget_rejected_before_parent_reads_or_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/"missing", Path(tmp)/"child"
            for value in (0, -1, True, 2.5, "2"):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                    extension.run(source, output, "smoke", protocol=self.protocol(), cpu_threads=value, plan_only=True)
            with self.assertRaisesRegex(ValueError, "CPU execution"):
                extension.run(source, output, "smoke", protocol=self.protocol(), device="cuda", cpu_threads=2, plan_only=True)
            self.assertFalse(output.exists())

    def test_cpu_budget_and_native_limits_are_pinned_across_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/"parent", Path(tmp)/"child"
            self.parent(source)
            previous = self.torch.get_num_threads()
            observed = []
            original = extension.run_lyapunov
            def record_threads(*args, **kwargs):
                observed.append(self.torch.get_num_threads())
                return original(*args, **kwargs)
            with patch.dict(os.environ, {"VECLIB_MAXIMUM_THREADS": "2", "OMP_NUM_THREADS": "2"}):
                with patch.object(extension, "run_lyapunov", side_effect=record_threads):
                    self.run_tiny(source, output, cpu_threads=2)
                self.assertEqual(observed, [2]*4)
                self.assertEqual(self.torch.get_num_threads(), previous)
                identity = storage.read_json(output/"extension_identity.json.gz")
                runtime = identity["cpu_execution"]
                self.assertEqual(runtime["intraop_threads"], 2)
                self.assertEqual(runtime["interop_threads"], self.torch.get_num_interop_threads())
                self.assertEqual(runtime["thread_environment"]["VECLIB_MAXIMUM_THREADS"], "2")
                with patch.object(extension, "run_lyapunov", side_effect=AssertionError("remeasured")):
                    self.run_tiny(source, output, cpu_threads=2, resume=True)
                with self.assertRaises(storage.IdentityMismatch):
                    self.run_tiny(source, output, cpu_threads=1, resume=True)
                with patch.dict(os.environ, {"VECLIB_MAXIMUM_THREADS": "4"}):
                    with self.assertRaises(storage.IdentityMismatch):
                        self.run_tiny(source, output, cpu_threads=2, resume=True)
            self.assertEqual(self.torch.get_num_threads(), previous)

    def test_cpu_thread_setting_restored_when_measurement_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/"parent", Path(tmp)/"child"
            self.parent(source)
            previous = self.torch.get_num_threads()
            with patch.object(extension, "run_lyapunov", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    self.run_tiny(source, output, cpu_threads=2)
            self.assertEqual(self.torch.get_num_threads(), previous)

    def test_unsafe_output_and_missing_parent_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"parent"
            self.parent(source)
            for output in (source, source/"child", source.parent):
                with self.assertRaises(ValueError):
                    extension.run(source, output, "smoke", protocol=self.protocol(), plan_only=True)
            (source/"checkpoints/terminal/a_s11.json.gz").unlink()
            with self.assertRaises(FileNotFoundError):
                extension.run(source, Path(tmp)/"child", "smoke", protocol=self.protocol(), plan_only=True)

    def test_validation_requires_matching_phase_frozen_receipt_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"parent"
            self.parent(source, stage="validation", seeds=(101, 102))
            with self.assertRaisesRegex(ValueError, "phase"):
                extension.run(source, Path(tmp)/"child", "smoke", protocol=self.protocol(), plan_only=True)
            with self.assertRaisesRegex(ValueError, "development_evidence"):
                extension.run(source, Path(tmp)/"child", "smoke", protocol=self.protocol(phase="validation_confirmation"), plan_only=True)
            frozen = storage.read_json(source/"frozen_navigation.json.gz")
            frozen["payload"]["test"] = "modified"
            storage.atomic_write_json_gz(source/"frozen_navigation.json.gz", frozen)
            with self.assertRaises(storage.CheckpointIntegrityError):
                extension.verify_parent(source, "smoke")

    def test_tiny_forward_only_run_preserves_parent_and_resumes_without_remeasurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/"parent", Path(tmp)/"child"
            self.parent(source)
            before = {str(p.relative_to(source)): storage._sha_file(p) for p in source.rglob("*") if p.is_file()}
            summary = self.run_tiny(source, output)
            self.assertEqual(summary["status_counts"], {"measured": 4})
            rows = storage.read_json(output/"results.json.gz")
            for row in rows:
                self.assertTrue(row["model_unchanged"])
                self.assertEqual(row["native_seed"], row["seed"] + 90000000)
                self.assertAlmostEqual(row["late_exponent"], -.02, places=13)
                self.assertEqual(row["optimizer_updates"], 0)
                self.assertEqual(len(row["trajectory_exponents"]), 2)
            with patch.object(extension, "run_lyapunov", side_effect=AssertionError("repeated measurement")):
                self.run_tiny(source, output, resume=True)
            after = {str(p.relative_to(source)): storage._sha_file(p) for p in source.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            with self.assertRaises(storage.IdentityMismatch):
                self.run_tiny(source, output, self.protocol(measurement=self.recipe(trajectories=3)), resume=True)
            with patch.object(extension, "sources", return_value={"changed": "source"}):
                with self.assertRaises(storage.IdentityMismatch):
                    self.run_tiny(source, output, resume=True)

    def test_unavailable_origin_kept_and_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp)/"parent", Path(tmp)/"child"
            self.parent(source, unavailable=True)
            with patch.object(extension, "origin_payload", side_effect=AssertionError("loaded unavailable origin")):
                summary = extension.run(source, output, "smoke", protocol=self.protocol())
            self.assertEqual(summary["status_counts"], {"unavailable_parent_origin": 4})

    def test_expanded_R_O_keeps_native_input_and_orientation_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_step = engine.runtime._diag_gate_step
            seen = {}
            initial_tangents = {}
            results = {}
            for r, o in ((2, 2), (3, 4)):
                inputs = []
                def observe(model, hidden, current, tangent, **kwargs):
                    if not inputs:
                        initial_tangents[r, o] = tangent.cpu().numpy().reshape(r, o, 2).copy()
                    inputs.append(current.cpu().numpy().reshape(r, o, 1).copy())
                    return original_step(model, hidden, current, tangent, **kwargs)
                folder = Path(tmp)/f"R{r}O{o}"
                with patch.object(engine.runtime, "_diag_gate_step", side_effect=observe):
                    results[r, o] = engine.run_lyapunov(self.model(), self.recipe(trajectories=r, tangent_orientations=o),
                        11 + extension.SEED_OFFSET, AuditJob(folder, {"test": [r, o]}))
                seen[r, o] = np.asarray(inputs)
            np.testing.assert_array_equal(seen[2, 2], seen[3, 4][:, :2, :2])
            np.testing.assert_array_equal(initial_tangents[2, 2], initial_tangents[3, 4][:2, :2])
            a = np.asarray(results[2, 2]["convergence"][-1]["late_orientation_exponents"])
            b = np.asarray(results[3, 4]["convergence"][-1]["late_orientation_exponents"])
            np.testing.assert_allclose(a, b[:2, :2], rtol=1e-12, atol=1e-14)

    def test_validation_evidence_pins_recipe_selection_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.parent(root/"development")
            self.run_tiny(root/"development", root/"calibration")
            self.parent(root/"validation", stage="validation", seeds=(101, 102))
            plan = storage.read_json(root/"calibration/plan.json.gz")
            evidence = dict(archive=str(root/"calibration"),
                summary_sha256=storage._sha_file(root/"calibration/summary.json.gz"),
                protocol_sha256=plan["protocol_sha256"], validation_outcomes_used=False,
                reviewed_sufficient=True, review_note="Tiny analytic fixture; finite-window criteria reviewed, not an asymptotic claim.")
            protocol = self.protocol(phase="validation_confirmation", development_evidence=evidence)
            out = root/"confirmation"
            accepted = extension.run(root/"validation", out, "smoke", protocol=protocol, plan_only=True)
            self.assertEqual(accepted["stage"], "validation")
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "disjoint"):
                extension.run(root/"validation", root/"calibration"/"nested", "smoke", protocol=protocol, plan_only=True)
            for field, value in (("reviewed_sufficient", False), ("review_note", ""), ("validation_outcomes_used", True)):
                changed = copy.deepcopy(protocol)
                changed["development_evidence"][field] = value
                with self.assertRaises(ValueError):
                    extension.run(root/"validation", out, "smoke", protocol=changed, plan_only=True)
            changed = copy.deepcopy(protocol)
            changed["measurement"]["trajectories"] = 3
            with self.assertRaises(storage.CheckpointIntegrityError):
                extension.run(root/"validation", out, "smoke", protocol=changed, plan_only=True)
            changed = copy.deepcopy(protocol)
            changed["selection"]["candidate_ids"] = ["a"]
            with self.assertRaises(ValueError):
                extension.run(root/"validation", out, "smoke", protocol=changed, plan_only=True)


if __name__ == "__main__":
    unittest.main()
