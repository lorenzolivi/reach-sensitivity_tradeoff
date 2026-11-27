"""Prospective physical controls, fixed recipes and isolated objective mapping."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_refinement_artifacts import load_refinement
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments import rnn_navigation_front_refinement as refinement
from rstlib.experiments.navigation_pooled_reach import settings
from rstlib.profiles import load_profile


def fixture(root):
    raw = load_profile("smoke")
    raw["navigation"].update(stage="development", seed=9002610050, development_seeds=3)
    cfg = nav.resolved_config(raw)
    seeds = nav.phase_seeds(cfg, "development")
    # Same geometry as the five descriptive full-profile boundary vertices.
    pairs = [(.005, .003), (.005, .005), (.0025, .003), (.0025, .0049), (.0025, .005)]
    controls = [dict(control_id=f"anchor{i}", kappa=k, eta=e) for i, (k, e) in enumerate(pairs)]
    controls += [dict(control_id="outer", kappa=.00125, eta=.05)]
    ids = [r["control_id"] for r in controls[:5]]
    records = [dict(candidate_id=c["control_id"], seed=s, kappa_act=c["kappa"], eta_G=c["eta"])
               for c in controls for s in seeds]
    source, reach, fiber = (root / name / "rnn" for name in ("parent", "reach", "fiber"))
    manifest = dict(status="complete", stage="development", planned_seeds=seeds,
        networks=[dict(candidate_id="anchor0", seed=s) for s in seeds])
    for path in (source, reach, fiber):
        path.mkdir(parents=True)
    for path in (source, fiber):
        storage.atomic_write_json_gz(path / "network_manifest.json.gz", manifest)
    provenance = dict(original_records_sha256="parent", reach_identity_sha256="identity",
        results_sha256="results", contract="pooled", recipe=settings("smoke", cfg["shared"]))
    parents = records, provenance, {}, cfg, manifest
    front = controls, ids, dict(boundary_ids=ids, controls_sha256="controlhash", provenance_sha256="provenancehash")
    return source, reach, fiber, parents, front


class RefinementTests(unittest.TestCase):
    def test_storage_subtotal_matches_saved_array_shapes_and_scales(self):
        recipe = dict(taus=[2., 5.], fitting_blocks=3, total_fitting_samples=12,
            test_samples=5, test_replicates=2, input_dim=1, chunk_steps=3)
        estimate = refinement._probe_storage(recipe, hidden_size=4, origins=7)
        # D=5 including the intercept; four held-out chunks each keep two
        # float64 sums per target. Features and warm-up arrays are not saved.
        expected = dict(fitting_raw_inputs_targets=12 * (4 + 2*8),
            test_raw_inputs_targets_predictions=10 * (4 + 2*16),
            full_gram_matrices=3 * 8 * 5**2,
            fitting_cross_target_squares_counts=3 * (8*5*2 + 8*2 + 8),
            test_chunk_error_summaries=4 * 2 * 2 * 8,
            readout_weights_and_scalars=8*5*2 + 8*2 + 16)
        self.assertEqual(estimate["per_origin_components_bytes"], expected)
        self.assertEqual(estimate["all_origins_uncompressed_payload_bytes"], 7 * sum(expected.values()))
        twice = refinement._probe_storage(recipe, hidden_size=4, origins=14)
        self.assertEqual(twice["all_origins_uncompressed_payload_bytes"], 2 * estimate["all_origins_uncompressed_payload_bytes"])
        wider = refinement._probe_storage(recipe, hidden_size=9, origins=7)
        self.assertEqual(wider["per_origin_components_bytes"]["full_gram_matrices"], 4 * expected["full_gram_matrices"])
        self.assertFalse(estimate["actual_disk_usage_estimated"])

    def test_sixteen_genuine_new_controls_and_no_objective_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, parents, front = fixture(Path(tmp))
            controls, ids, _ = front
            planned = refinement.targeted_controls(controls, ids, parents[3])
            self.assertEqual(len(planned), 16)
            self.assertEqual(sum(c["design_kind"] == "gap" for c in planned), 12)
            self.assertEqual(sum(c["design_kind"] == "neighbor_probe" for c in planned), 4)
            original = {(c["kappa"], c["eta"]) for c in controls}
            self.assertEqual(len({(c["kappa_act"], c["eta_G"]) for c in planned}), 16)
            for c in planned:
                self.assertNotIn((c["kappa_act"], c["eta_G"]), original)
                self.assertFalse({"stability", "reach", "horizon", "beta"} & c.keys())
            # The midpoint is geometric in physical controls, not objective space.
            midpoint = next(c for c in planned if c["candidate_id"] == "refine_g00_q2")
            self.assertAlmostEqual(midpoint["eta_G"], (.003 * .005) ** .5)

    def test_default_plan_preserves_recipe_and_does_not_construct_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reach, fiber, parents, front = fixture(Path(tmp))
            output = Path(tmp) / "output" / "rnn"
            with patch.object(refinement, "_parents", return_value=parents), \
                 patch.object(refinement, "_read_front", return_value=front), \
                 patch.object(nav.shared, "_torch", side_effect=AssertionError("plan constructed torch")):
                design = refinement.draft_design(source, reach, fiber, Path(tmp)/"front", "smoke")
                plan = refinement.run(source, reach, output, "smoke", design=design,
                    front_source=Path(tmp)/"front", fiber_source=fiber)
            self.assertFalse(output.exists())
            self.assertEqual(plan["planned_seeds"], parents[-1]["planned_seeds"])
            self.assertEqual(plan["recipe"], parents[1]["recipe"])
            self.assertEqual(plan["budget"]["planned_networks"], 48)
            self.assertEqual(plan["budget"]["response_optimizer_updates"], 0)
            cfg = refinement._config(parents[3], plan, output, "cpu", False)
            self.assertEqual(nav.phase_seeds(cfg, "development"), plan["planned_seeds"])
            self.assertEqual(cfg["shared"]["hidden_size"], parents[3]["shared"]["hidden_size"])
            for key in ("train_steps", "measurement_steps", "frozen_settle_steps", "task_design"):
                self.assertEqual(cfg["shared"][key], parents[3]["shared"][key])
            self.assertFalse(cfg["navigation"]["lyapunov_enabled"])
            self.assertTrue(cfg["navigation"]["save_origin_checkpoints"])
            origin = sum(parents[3]["shared"][key] * n for key, n in
                (("train_steps", 1), ("frozen_settle_steps", 1), ("measurement_steps", 2)))
            self.assertEqual(plan["budget"]["maximum_optimizer_updates"], 48 * origin)

    def test_design_mutation_and_parent_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reach, fiber, parents, front = fixture(Path(tmp))
            with patch.object(refinement, "_parents", return_value=parents), patch.object(refinement, "_read_front", return_value=front):
                design = refinement.draft_design(source, reach, fiber, Path(tmp)/"front", "smoke")
                altered = copy.deepcopy(design)
                altered["payload"]["candidates"][0]["eta_G"] *= 1.001
                with self.assertRaises(storage.CheckpointIntegrityError):
                    refinement._validate_design(altered, design)
                altered["sha256"] = nav._digest(altered["payload"])
                with self.assertRaises(storage.IdentityMismatch):
                    refinement._validate_design(altered, design)
                with self.assertRaisesRegex(ValueError, "separate"):
                    refinement.run(source, reach, source, "smoke", design=design,
                        front_source=Path(tmp)/"front", fiber_source=fiber)

    def test_confirmation_is_fresh_and_requires_completed_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, reach, fiber, parents, front = fixture(Path(tmp))
            with patch.object(refinement, "_parents", return_value=parents), patch.object(refinement, "_read_front", return_value=front):
                design = refinement.draft_design(source, reach, fiber, Path(tmp)/"front", "smoke")
                self.assertFalse(set(design["payload"]["calibration_seeds"]) & set(design["payload"]["confirmation_seeds"]))
                kwargs = dict(design=design, front_source=Path(tmp)/"front", fiber_source=fiber, stage="confirmation")
                with self.assertRaisesRegex(ValueError, "calibration-source"):
                    refinement.run(source, reach, Path(tmp)/"confirm"/"rnn", "smoke", **kwargs)
                with patch.object(refinement, "_completed_calibration", return_value="verified"):
                    plan = refinement.run(source, reach, Path(tmp)/"confirm"/"rnn", "smoke",
                        calibration_source=Path(tmp)/"calibration", **kwargs)
                self.assertEqual(len(plan["candidates"]), 21)
                self.assertEqual(plan["budget"]["planned_networks"], 63)
                self.assertEqual(plan["planned_seeds"], design["payload"]["confirmation_seeds"])

    def test_seed_exception_only_applies_to_two_verified_parents(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, _, fiber, parents, _ = fixture(Path(tmp))
            cfg, manifest = parents[-2:]
            allowed = [(p, storage._sha_file(p / "network_manifest.json.gz")) for p in (source, fiber)]
            output = Path(tmp) / "output" / "rnn"
            refinement._seed_guard(cfg, output, manifest["planned_seeds"], allowed)
            other = Path(tmp) / "unrelated" / "rnn"
            other.mkdir(parents=True)
            storage.atomic_write_json_gz(other / "network_manifest.json.gz", manifest)
            with self.assertRaisesRegex(ValueError, "already reserved"):
                refinement._seed_guard(cfg, output, manifest["planned_seeds"], allowed)

    def test_runtime_isolated_response_and_lyapunov_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, parents, front = fixture(Path(tmp))
            plan = dict(candidates=refinement.targeted_controls(front[0], front[1], parents[3]),
                planned_seeds=parents[-1]["planned_seeds"], recipe=parents[1]["recipe"],
                refinement_stage="calibration", design_sha256="design")
            originals = nav.candidate_grid, nav.source_hashes, nav.validation_response_candidates, nav._finish_response_record
            runtime = refinement._runtime(plan, [])
            self.assertEqual(runtime.validation_response_candidates({}, plan["candidates"]), set())
            self.assertIsNot(runtime._run_bank.__globals__, nav._run_bank.__globals__)
            self.assertEqual(originals, (nav.candidate_grid, nav.source_hashes, nav.validation_response_candidates, nav._finish_response_record))
            cfg = refinement._config(parents[3], plan, Path(tmp)/"output", "cpu", False)
            record = dict(origin_task_score=.8, origin_stationary=True)
            runtime._finish_response_record(record, [], cfg)
            self.assertEqual(record["admissibility_status"], "not_qualified")
            self.assertIsNone(record["task_retention_passed"])

    def test_execute_never_creates_a_design_implicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            design = Path(tmp) / "missing.json"
            argv = ["--profile", "full", "--source", tmp, "--reach-source", tmp,
                "--front-source", tmp, "--output", str(Path(tmp)/"output"), "--design", str(design), "--execute"]
            with self.assertRaises(SystemExit), patch.object(refinement, "draft_design", side_effect=AssertionError("drafted during execute")):
                refinement.main(argv)
            self.assertFalse(design.exists())

    def test_tiny_actual_origin_training_pooled_reach_failure_and_terminal_resume(self):
        """Four planned origins, three measured and one terminal failure.

        Only the parent/design fixture is synthetic: training, spectra, pooled
        readouts, journals, receipts, verification and resume run their real code.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, reach, fiber, parents, front = fixture(root)
            with patch.object(refinement, "_parents", return_value=parents), patch.object(refinement, "_read_front", return_value=front):
                design = refinement.draft_design(source, reach, fiber, root/"front", "smoke")
            cfg = parents[3]
            cfg["shared"].update(hidden_size=4, train_steps=2, frozen_settle_steps=2,
                measurement_steps=2, measurement_snapshots=2, batch_size=2,
                probe_batch_size=2, probe_scored_steps=4, scored_input_steps=4,
                evaluation_batches=1, minimum_active_units=4)
            cfg["shared"]["task_design"]["scored_input_steps"] = 4
            cfg["navigation"].update(development_seeds=2, frozen_spectrum_snapshots=2)
            seeds = nav.phase_seeds(cfg, "development")
            parents[-1]["planned_seeds"] = seeds
            parents[-1]["networks"] = [dict(candidate_id="anchor0", seed=s) for s in seeds]
            for parent in (source, fiber):
                storage.atomic_write_json_gz(parent/"network_manifest.json.gz", parents[-1])
            body = design["payload"]
            body.update(candidates=body["candidates"][:2], calibration_seeds=seeds,
                confirmation_seeds=[s+1_000_000_000 for s in seeds], fixed_hidden_size=4,
                parent_manifest_sha256=storage._sha_file(source/"network_manifest.json.gz"),
                fiber_manifest_sha256=storage._sha_file(fiber/"network_manifest.json.gz"))
            design["sha256"] = nav._digest(body)
            original_factory = refinement._runtime

            def guarded_runtime(*args):
                runtime = original_factory(*args)
                runtime.response_branches = lambda *a, **k: self.fail("response branch ran")
                runtime.native_long_lyapunov = lambda *a, **k: self.fail("Lyapunov ran")
                return runtime

            train, calls = nav.shared.train, []

            def fail_once(state, steps, local, budget):
                if not calls:
                    calls.append(state["seed"])
                    raise nav.shared.TrainingNumericsError(dict(stage="injected test failure",
                        seed=state["seed"], completed_updates=state["step"], control_value=state["actuator"].eta_g))
                return train(state, steps, local, budget)

            output = root/"tiny"/"rnn"
            kwargs = dict(design=design, front_source=root/"front", fiber_source=fiber, plan_only=False)
            with patch.object(refinement, "draft_design", return_value=design), \
                 patch.object(refinement, "_parents", return_value=parents), \
                 patch.object(refinement, "_runtime", side_effect=guarded_runtime):
                with patch.object(nav.shared, "train", side_effect=fail_once):
                    result = refinement.run(source, reach, output, "smoke", **kwargs)
                self.assertEqual(result["planned_networks"], 4)
                self.assertEqual(result["completed_networks"], 3)
                self.assertEqual(result["numerical_failures"], 1)
                self.assertEqual(result["optimizer_updates"], 24)
                _, manifest, records, proof = load_refinement(output, "smoke", verify_chunks=True)
                self.assertEqual(len(records), 4)
                self.assertEqual(proof["stage"], "calibration")
                self.assertTrue(all(r["admissibility_status"] == "not_qualified" for r in records))
                self.assertTrue(all(not r["response_planned"] for r in manifest["networks"]))
                self.assertEqual(storage.read_json(output/"lyapunov.json"), [])
                digest = storage._sha_file(output/"bank_records.json.gz")
                with patch.object(nav.shared, "train", side_effect=AssertionError("terminal case retrained")):
                    resumed = refinement.run(source, reach, output, "smoke", resume=True, **kwargs)
                self.assertEqual(resumed["optimizer_updates"], 24)
                self.assertEqual(digest, storage._sha_file(output/"bank_records.json.gz"))
                from rstlib.analysis import navigation_front_refinement as analysis
                parent_bundle = dict(records=[r for r in parents[0] if r["seed"] in seeds],
                    candidates=[dict(candidate_id=c["control_id"], kappa_act=c["kappa"], eta_G=c["eta"]) for c in front[0]],
                    seeds=seeds, cfg=cfg, sources=[source, reach, fiber], provenance=dict(pooled=parents[1]))
                with patch.object(analysis.front, "load_development", return_value=parent_bundle):
                    figure, analysis_proof = analysis.analyze(output, output/"analysis", profile="smoke", replicates=4, dpi=400)
                    with self.assertRaisesRegex(ValueError, "separate"):
                        analysis.analyze(output, output/"measurements", profile="smoke", replicates=4, dpi=400)
                    # A previously created product may never redirect an update
                    # into one of the immutable case archives.
                    figure.unlink()
                    figure.symlink_to(output/"bank_records.json.gz")
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        analysis.analyze(output, output/"analysis", profile="smoke", replicates=4, dpi=400)
                    figure.unlink()
                self.assertEqual(analysis_proof["figure"]["controls"], 8)
                self.assertEqual(analysis_proof["figure"]["front_edges"], 0)
                self.assertEqual(analysis_proof["figure"]["planned_network_observations"], 16)
                bad = storage.read_json(output/"bank_records.json.gz")
                bad.pop()
                storage.atomic_write_json_gz(output/"bank_records.json.gz", bad)
                with self.assertRaises(storage.CheckpointIntegrityError):
                    load_refinement(output, "smoke")


if __name__ == "__main__":
    unittest.main()
