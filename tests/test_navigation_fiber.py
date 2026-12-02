"""Prospective single-control extension, source isolation and paired safeguards."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rstlib.core import navigation_storage as storage
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments import rnn_navigation_fiber as fiber
from rstlib.experiments.navigation_pooled_reach import settings
from rstlib.profiles import load_profile


def fixture(root, profile="smoke"):
    raw = load_profile(profile)
    raw["navigation"].update(stage="development", seed=9002610050,
        development_seeds=3 if profile == "smoke" else 10)
    cfg = nav.resolved_config(raw)
    seeds = nav.phase_seeds(cfg, "development")
    source, reach, out = root/"parent"/"rnn", root/"reach"/"rnn", root/"fiber"/"rnn"
    source.mkdir(parents=True)
    reach.mkdir(parents=True)
    manifest = dict(stage="development", status="complete", planned_seeds=seeds,
        networks=[dict(seed=s, candidate_id="k000_e000") for s in seeds])
    storage.atomic_write_json_gz(source/"network_manifest.json.gz", manifest)
    provenance = dict(original_records_sha256="parent", reach_identity_sha256="reach",
        results_sha256="results", merged_records_sha256="platform-dependent",
        recipe=settings(profile, cfg["shared"]))
    records = [dict(seed=s, candidate_id="k000_e000", kappa_act=.00125, eta_G=.003) for s in seeds]
    return source, reach, out, (records, provenance, cfg, manifest)


class FiberPlanningTests(unittest.TestCase):
    def test_fixed_single_control_and_all_paired_seeds(self):
        for profile in ("smoke", "full"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as tmp:
                source, reach, out, parent = fixture(Path(tmp), profile)
                before = nav.source_hashes()
                with patch.object(fiber, "load_endpoint", return_value=parent), \
                     patch.object(fiber, "assert_prospective", return_value={"validation_outcomes_used": False}), \
                     patch.object(nav.shared, "_torch", side_effect=AssertionError("plan constructed torch")):
                    plan = fiber.run(source, reach, out, profile, plan_only=True)
                self.assertEqual(len(plan["candidates"]), 1)
                self.assertEqual(plan["planned_seeds"], parent[3]["planned_seeds"])
                self.assertEqual(plan["candidates"][0]["eta_G"], .00490)
                self.assertEqual(plan["candidates"][0]["kappa_act"], .0025)
                self.assertTrue(plan["candidates"][0]["interior"])
                self.assertEqual(plan["budget"]["by_stage"]["development"], 720 if profile == "smoke" else 58640)
                self.assertEqual(plan["budget"]["forward_only_per_network"]["kernel_fit_replicates"], 1)
                self.assertFalse(any(key.startswith("prospective_power") for key in plan["budget"]))
                self.assertEqual(plan["recipe"]["total_fitting_samples"], 768 if profile == "smoke" else 49152)
                self.assertNotIn("merged_records_sha256", plan["provenance"])
                self.assertFalse(out.exists())
                self.assertEqual(before, nav.source_hashes())

    def test_advisory_validation_power_rounding_is_not_fiber_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reach, out, parent = fixture(Path(tmp))
            with patch.object(fiber, "load_endpoint", return_value=parent), \
                 patch.object(fiber, "assert_prospective", return_value={"validation_outcomes_used": False}):
                plans = []
                for probability in (.9999860723021903, .9999860723021902):
                    with patch.object(nav._contract(), "prospective_power", return_value={"class_power": probability}):
                        plans.append(fiber.run(source, reach, out, "smoke", plan_only=True))
                self.assertEqual(plans[0], plans[1])

    def test_parent_bounds_and_existing_control_are_not_overridden(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reach, out, parent = fixture(Path(tmp))
            with patch.object(fiber, "load_endpoint", return_value=parent), \
                 patch.object(fiber, "assert_prospective", return_value={"validation_outcomes_used": False}):
                for output in (source, source/"child", source.parent):
                    with self.assertRaisesRegex(ValueError, "separate"):
                        fiber.run(source, reach, output, "smoke", plan_only=True)
                parent[0][0].update(kappa_act=fiber.KAPPA, eta_G=fiber.ETA)
                with self.assertRaisesRegex(ValueError, "already exists"):
                    fiber.run(source, reach, out, "smoke", plan_only=True)

    def test_module_adapter_does_not_patch_shared_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reach, out, parent = fixture(Path(tmp))
            with patch.object(fiber, "load_endpoint", return_value=parent), \
                 patch.object(fiber, "assert_prospective", return_value={"validation_outcomes_used": False}):
                plan, cfg, _ = fiber._parent_plan(source, reach, out, "smoke")
            original = (nav.candidate_grid, nav.source_hashes, nav.validated_freeze, nav._check_no_seed_reuse)
            runtime = fiber._runtime(plan, source, out)
            self.assertEqual(runtime.candidate_grid(cfg)[0]["candidate_id"], fiber.CANDIDATE_ID)
            self.assertEqual(original, (nav.candidate_grid, nav.source_hashes, nav.validated_freeze, nav._check_no_seed_reuse))
            self.assertIsNot(runtime._run_bank.__globals__, nav._run_bank.__globals__)
            self.assertEqual(runtime.CONTRACT, fiber.CONTRACT)

    def test_rounding_only_parent_reduction_does_not_change_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reach, out, parent = fixture(Path(tmp))
            with patch.object(fiber, "load_endpoint", return_value=parent), \
                 patch.object(fiber, "assert_prospective", return_value={"validation_outcomes_used": False}):
                first = fiber._parent_plan(source, reach, out, "smoke")[0]
                parent[1]["merged_records_sha256"] = "other-platform-rounding"
                second = fiber._parent_plan(source, reach, out, "smoke")[0]
                self.assertEqual(first, second)
                parent[1]["results_sha256"] = "changed-source-results"
                self.assertNotEqual(first, fiber._parent_plan(source, reach, out, "smoke")[0])

    def test_analysis_parent_loading_does_not_reauthorize_development(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reach, out, parent = fixture(Path(tmp))
            with patch.object(fiber, "load_endpoint", return_value=parent), \
                 patch.object(fiber, "assert_prospective", side_effect=AssertionError("later analysis rescanned validation")):
                plan, _, _ = fiber._parent_plan(source, reach, out, "smoke", prospective=False)
                self.assertIsNone(plan["prospective_review"])


class FiberSeedGuardTests(unittest.TestCase):
    def test_only_verified_parent_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reach, out, parent = fixture(Path(tmp))
            cfg, manifest = parent[2:]
            path = source/"network_manifest.json.gz"
            digest = storage._sha_file(path)
            fiber._paired_seed_guard(cfg, out, manifest["planned_seeds"], source, digest)
            other = Path(tmp)/"duplicate"/"rnn"
            other.mkdir(parents=True)
            storage.atomic_write_json_gz(other/"network_manifest.json.gz", manifest)
            with self.assertRaisesRegex(ValueError, "already reserved"):
                fiber._paired_seed_guard(cfg, out, manifest["planned_seeds"], source, digest)

    def test_parent_mutation_and_validation_role_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, _, out, parent = fixture(Path(tmp))
            cfg, manifest = parent[2:]
            path = source/"network_manifest.json.gz"
            digest = storage._sha_file(path)
            manifest["stage"] = "validation"
            storage.atomic_write_json_gz(path, manifest)
            with self.assertRaisesRegex(storage.CheckpointIntegrityError, "changed"):
                fiber._paired_seed_guard(cfg, out, manifest["planned_seeds"], source, digest)
            with self.assertRaisesRegex(storage.IdentityMismatch, "completed development"):
                fiber._paired_seed_guard(cfg, out, manifest["planned_seeds"], source, storage._sha_file(path))

    def test_unrelated_rng_overlap_still_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, _, out, parent = fixture(Path(tmp))
            cfg, manifest = parent[2:]
            other = Path(tmp)/"other"/"rnn"
            other.mkdir(parents=True)
            intervals = nav.rng_seed_intervals(cfg, manifest["planned_seeds"])
            storage.atomic_write_json_gz(other/"network_manifest.json.gz", dict(
                networks=[dict(seed=42)], rng_seed_intervals=intervals[:1]))
            with self.assertRaisesRegex(ValueError, "RNG role"):
                fiber._paired_seed_guard(cfg, out, manifest["planned_seeds"], source,
                    storage._sha_file(source/"network_manifest.json.gz"))


class FiberRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.source = cls.root/"results/exp3_navigation_development_smoke/rnn"
        cls.reach = cls.root/"results/exp3_navigation_reach_smoke/rnn"
        if not (cls.source/"network_manifest.json.gz").exists() or not (cls.reach/"summary.json.gz").exists():
            raise unittest.SkipTest("integration check uses the verified local smoke parents")

    def test_actual_training_pooled_endpoint_and_terminal_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"/"rnn"
            # The guard's own focused tests above exercise global collisions;
            # integration permits testing when a canonical smoke run exists.
            with patch.object(fiber, "_paired_seed_guard"):
                summary = fiber.run(self.source, self.reach, out, "smoke", device="cpu")
                self.assertEqual(summary["completed_networks"], 3)
                self.assertEqual(summary["optimizer_updates"], 720)
                records, _, cfg, _ = fiber.load_fiber(self.source, self.reach, out, "smoke", verify_chunks=True)
                self.assertEqual(len(records), 3)
                self.assertTrue(all(r["kernel_fitting_blocks"] == 3 and r["kernel_fit_replicates"] == 1 for r in records))
                self.assertTrue(all(r["kernel_train_samples_per_fit"] == 768 for r in records))
                before = storage._sha_file(out/"bank_records.json.gz")
                with patch.object(nav.shared, "train", side_effect=AssertionError("terminal work trained again")):
                    resumed = fiber.run(self.source, self.reach, out, "smoke", device="cpu", resume=True)
                self.assertEqual(resumed["optimizer_updates"], 720)
                self.assertEqual(before, storage._sha_file(out/"bank_records.json.gz"))
                with patch.object(fiber, "sources", return_value={"changed": "source"}):
                    with self.assertRaises(storage.IdentityMismatch):
                        fiber.run(self.source, self.reach, out, "smoke", device="cpu", resume=True)

            moved = Path(tmp)/"renamed"/"fiber"/"rnn"
            moved.parent.mkdir(parents=True)
            out.rename(moved)
            relocated, _, _, _ = fiber.load_fiber(self.source, self.reach, moved, "smoke", verify_chunks=True)
            self.assertEqual(relocated, records)

    def test_interrupted_training_resumes_committed_seed_and_keeps_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"/"rnn"
            original_factory = fiber._runtime
            def fault_runtime(*args):
                runtime = original_factory(*args)
                original_commit = runtime._Journal.commit
                def commit(journal):
                    original_commit(journal)
                    if journal.budget.completed == 8:
                        raise InterruptedError("simulated interruption after committed training")
                runtime._Journal.commit = commit
                return runtime
            with patch.object(fiber, "_paired_seed_guard"), patch.object(fiber, "_runtime", side_effect=fault_runtime):
                with self.assertRaises(InterruptedError):
                    fiber.run(self.source, self.reach, out, "smoke", device="cpu")
            with patch.object(fiber, "_paired_seed_guard"):
                result = fiber.run(self.source, self.reach, out, "smoke", device="cpu", resume=True)
                self.assertEqual(result["optimizer_updates"], 720)
                self.assertEqual(result["completed_networks"], 3)
                records, _, _, _ = fiber.load_fiber(self.source, self.reach, out, "smoke", verify_chunks=True)
                self.assertEqual({r["seed"] for r in records}, {1202610050,1202710050,1202810050})
                self.assertEqual(result["resumed_networks"], 1)

    def test_numerical_failures_are_terminal_without_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"/"rnn"
            def fail(state, steps, cfg, budget):
                raise nav.shared.TrainingNumericsError(dict(stage="injected training failure",
                    seed=state["seed"], completed_updates=state["step"], control_value=state["actuator"].eta_g))
            with patch.object(fiber, "_paired_seed_guard"), patch.object(nav.shared, "train", side_effect=fail):
                result = fiber.run(self.source, self.reach, out, "smoke", device="cpu")
            self.assertEqual(result["planned_networks"], 3)
            self.assertEqual(result["numerical_failures"], 3)
            self.assertEqual(result["optimizer_updates"], 0)
            records, _, _, _ = fiber.load_fiber(self.source, self.reach, out, "smoke", verify_chunks=True)
            self.assertEqual(len(records), 3)
            self.assertTrue(all(r["status"] == "numerical_failure" for r in records))
            with patch.object(fiber, "_paired_seed_guard"), \
                 patch.object(nav.shared, "train", side_effect=AssertionError("failed seed retried")):
                resumed = fiber.run(self.source, self.reach, out, "smoke", device="cpu", resume=True)
            self.assertEqual(resumed["numerical_failures"], 3)


if __name__ == "__main__":
    unittest.main()
