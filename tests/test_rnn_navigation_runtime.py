"""Artifact-only and mocked-runtime checks.  No recurrent network is trained."""

import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.experiments import rnn_navigation as runtime
from rstlib.profiles import load_profile


class NavigationRuntimeTests(unittest.TestCase):
    def config(self, stage="plan"):
        cfg = load_profile("smoke")
        cfg["navigation"] = dict(stage=stage, development_seeds=3,
            kappa_values=[.00125, .0025, .005], eta_values=[.003, .009, .027],
            response_updates=32, save_origin_checkpoints=False, lyapunov_enabled=False)
        cfg["navigation"]["capture_persistence_checkpoints"] = False
        return cfg

    def test_plan_is_artifact_only_and_counts_all_validation_points(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runtime.shared, "_torch", side_effect=AssertionError("planning imported torch")):
                summary = runtime.run(self.config(), directory)
            self.assertEqual(summary["optimizer_updates"], 0)
            budget = runtime._read(Path(directory) / "planned_budget.json")
            self.assertEqual(budget["n_candidates"], 9)
            self.assertEqual(budget["by_stage"]["validation"], 9 * 24 * (80 + 5 * 32))
            self.assertIn("kernel_input_steps", budget["forward_only_per_network"])
            self.assertIn("prospective_power", budget)
            with self.assertRaisesRegex(ValueError, "empty output"):
                runtime.run(self.config(), directory)

    def test_settings_are_strict_and_validation_is_blocked_before_torch(self):
        cfg = self.config()
        cfg["navigation"].update(device="cpu", eta_values=".003,.009,.027")
        resolved = runtime.resolved_config(cfg)
        self.assertEqual(resolved["shared"]["device"], "cpu")
        self.assertEqual(resolved["navigation"]["eta_values"], [.003, .009, .027])
        enlarged = self.config()
        enlarged["navigation"]["validation_seeds"] = 32
        enlarged_cfg = runtime.resolved_config(enlarged)
        self.assertEqual(enlarged_cfg["navigation"]["validation_seed_count"], 32)
        self.assertEqual(len(runtime.phase_seeds(enlarged_cfg, "validation")), 32)
        conflicted = copy.deepcopy(enlarged)
        conflicted["navigation"]["validation_seed_count"] = 24
        with self.assertRaisesRegex(ValueError, "validation_seeds"):
            runtime.resolved_config(conflicted)
        for key, value, message in (("made_up", 1, "unknown"),
                                    ("dataset", "electricity", "synthetic"),
                                    ("development_seeds", 2, "replication"),
                                    ("gain_floor", -1, "protocol")):
            modified = self.config()
            modified["navigation"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                runtime.resolved_config(modified)
        overlapping = self.config()
        overlapping["navigation"]["validation_seed_offset"] = 10000000
        with self.assertRaisesRegex(ValueError, "RNG seed roles overlap"):
            runtime.resolved_config(overlapping)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runtime.shared, "_torch", side_effect=AssertionError("validation imported torch")):
                with self.assertRaisesRegex(ValueError, "full profile"):
                    runtime.run(self.config("validation"), directory)
                full = self.config("validation")
                full["profile"]["name"] = "full"
                full["navigation"]["development_seeds"] = 10
                with self.assertRaisesRegex(ValueError, "frozen_file"):
                    runtime.run(full, directory)

    def test_development_artifact_freezes_replays_and_gates_validation_without_training(self):
        config = self.config("freeze")
        config["profile"]["name"] = "full"
        config["navigation"]["development_seeds"] = 10
        config["navigation"]["bootstrap_replicates"] = 200
        # This fixture checks artifact routing with unequal objective laws,
        # rather than claiming to demonstrate an informative control fiber.
        config["navigation"]["minimum_informative_fibers"] = 0
        config["navigation"]["reviewed_requirements"] = True
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            development = root / "development"
            development.mkdir()
            requirements_path = root / "requirements.json"
            config["navigation"].update(development_dir=str(development), requirements_file=str(requirements_path))
            cfg = runtime.resolved_config(config)
            candidates = runtime.candidate_grid(cfg)
            values = [(10, 12, 10), (20, 24, 8), (30, 36, 7), (15, 18, 9),
                      (25, 30, 6), (40, 48, 4), (18, 22, 8.5), (35, 42, 5), (50, 60, 3)]
            records = [dict(candidate_id=candidate["candidate_id"], seed=seed,
                beta=.4, information=1 / stability, information_source="fitted_truncated_pareto_scalar",
                task_score=.95, origin_task_score=.95, central_task_score=.94, task_retention_passed=True,
                stationary=True, gain_kappa=.1, gain_eta=-.2, support_valid=True,
                optimizer_state_complete=True, numerical_resolved=True,
                horizon=dict(status="interval", lower=low, upper=high))
                for seed in runtime.phase_seeds(cfg, "development")
                for candidate, (low, high, stability) in zip(candidates, values)]
            requirements = [dict(id="easy", kind="comfortable", minimum_horizon=8, minimum_stability=7),
                dict(id="edge", kind="near_envelope", minimum_horizon=30, minimum_stability=2.9),
                dict(id="none", kind="infeasible", minimum_horizon=100, minimum_stability=20),
                dict(id="middle", kind="interior", minimum_horizon=23, minimum_stability=5.5)]
            requirements_path.write_text(json.dumps(dict(requirements=requirements,
                power_review=dict(positive_resolved_accuracy=.9, negative_resolved_accuracy=.9,
                                  positive_unknown_fraction=.02, negative_unknown_fraction=.02))))
            (development / "bank_records.json").write_text(json.dumps(records))
            runtime.write_json(development / "resolved_config.json", cfg)
            (development / "network_manifest.json").write_text(json.dumps(dict(stage="development", status="complete",
                source_hashes={"test": "fixed"}, scientific_config_sha256=runtime._digest(runtime.scientific_config(cfg)),
                development_scientific_config_sha256=runtime._digest(runtime.development_scientific_config(cfg)),
                bank_records_sha256=runtime._digest(records))))
            development_cfg = cfg
            config["navigation"]["validation_seeds"] = 32
            cfg = runtime.resolved_config(config)
            self.assertEqual(runtime.development_scientific_config(development_cfg),
                             runtime.development_scientific_config(cfg))
            self.assertNotEqual(runtime.scientific_config(development_cfg), runtime.scientific_config(cfg))
            with patch.object(runtime, "source_hashes", return_value={"test": "fixed"}), \
                 patch.object(runtime.shared, "_torch", side_effect=AssertionError("artifact stage imported torch")):
                summary = runtime.run(config, root / "freeze")
                self.assertEqual(summary["status"], "frozen")
                frozen_path = root / "freeze" / "frozen_navigation.json.gz"
                frozen = runtime.validated_freeze(frozen_path, cfg)
                review = frozen["payload"]["prospective_validation_design_review"]
                self.assertEqual(review["originally_planned_validation_seeds"], 24)
                self.assertEqual(review["frozen_validation_seeds"], 32)
                self.assertTrue(review["enlarged_before_validation"])
                self.assertEqual(frozen["payload"]["frozen"]["comparators"]["lyapunov"]["status"], "unreviewed_route")
                validation = copy.deepcopy(config)
                validation["navigation"].update(stage="validation", frozen_file=str(frozen_path))
                with patch.object(runtime, "_run_bank", return_value={"status": "mock_not_trained"}) as bank:
                    runtime.run(validation, root / "validation")
                    bank.assert_called_once()
                    self.assertEqual(runtime._read(root / "validation" / "frozen_navigation.json"), frozen)
                altered = runtime.resolved_config(validation)
                altered["navigation"]["probe_log_step"] = .07
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    runtime.validated_freeze(frozen_path, altered)
                smaller = copy.deepcopy(validation)
                smaller["navigation"]["validation_seeds"] = 24
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    runtime.validated_freeze(frozen_path, runtime.resolved_config(smaller))
                changed = copy.deepcopy(cfg)
                changed["navigation"]["probe_log_step"] = .07
                with self.assertRaisesRegex(ValueError, "recipe configurations differ"):
                    runtime._freeze(changed, root / "changed_recipe")
                # A development plan with 32 validation seeds cannot later be
                # shrunk to 24, even though no validation has run yet.
                runtime.write_json(development / "resolved_config.json", cfg)
                manifest = runtime._read(development / "network_manifest.json")
                manifest["scientific_config_sha256"] = runtime._digest(runtime.scientific_config(cfg))
                (development / "network_manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "not reduced"):
                    runtime._freeze(development_cfg, root / "reduced")
                damaged = copy.deepcopy(frozen)
                damaged["payload"]["validation_seeds"][0] += 1
                runtime.write_json(frozen_path, damaged)
                with self.assertRaisesRegex(ValueError, "hash"):
                    runtime.validated_freeze(frozen_path, cfg)

    def test_response_clones_change_both_physical_directions_with_paired_randomness(self):
        cfg = runtime.resolved_config(self.config())
        base = dict(candidate_id="k001_e001", origin_model_sha256="origin")
        initial = dict(seed=123, step=80, actuator=SimpleNamespace(kappa_act=.0025, eta_g=.009), paired_rng="same")
        captures = []

        def train(state, steps, _cfg, _budget):
            captures.append((state["actuator"].kappa_act, state["actuator"].eta_g, state["paired_rng"]))

        def fixed(state, *_):
            beta = 2 * math.log(state["actuator"].kappa_act) - 3 * math.log(state["actuator"].eta_g)
            return dict(beta_hat=beta, valid=True, model_sha256="branch"), {}

        with tempfile.TemporaryDirectory() as directory:
            progress = []
            with patch.object(runtime.shared, "clone_state", side_effect=lambda state, _: copy.deepcopy(state)), \
                 patch.object(runtime.shared, "train", side_effect=train), \
                 patch.object(runtime.response, "observe", return_value=({"within_window_ks": .01}, {})), \
                 patch.object(runtime, "frozen_spectrum", side_effect=fixed), \
                 patch.object(runtime.shared, "score", return_value=([.95, .9], (np.zeros((1, 2)), np.zeros((1, 2))))):
                runtime.response_branches(initial, base, cfg["shared"], cfg["navigation"], None,
                                          Path(directory) / "mock", progress)
        self.assertEqual(len(captures), 5)
        self.assertTrue(all(row[2] == "same" for row in captures))
        self.assertAlmostEqual(captures[1][0] / .0025, math.exp(-.08))
        self.assertAlmostEqual(captures[2][0] / .0025, math.exp(.08))
        self.assertAlmostEqual(captures[3][1] / .009, math.exp(-.08))
        self.assertAlmostEqual(captures[4][1] / .009, math.exp(.08))
        record = dict(origin_task_score=.96, origin_stationary=True, information=4.)
        runtime._finish_response_record(record, progress, cfg)
        self.assertAlmostEqual(record["gain_kappa"], 2.)
        self.assertAlmostEqual(record["gain_eta"], -3.)
        self.assertAlmostEqual(record["gain_norm"], math.sqrt(13))
        self.assertEqual(record["task_score"], .96)
        self.assertEqual(record["central_task_score"], .95)
        self.assertTrue(record["task_retention_passed"])

    def test_numerical_failure_keeps_all_records_and_marks_later_branches_unavailable(self):
        cfg = self.config("development")
        total = 9 * 3
        calls = []

        def origin(local, device, eta, seed, budget, prefix, journal):
            calls.append((eta, seed))
            journal.state = dict(model=object(), seed=seed, step=80)
            journal.active["original"] = dict(beta_hat=.4, task_score=.95,
                reach_task_score=.9, within_window_ks=.01, between_window_ks=.01)
            return journal.state, journal.active["original"]

        def probes(initial, record, local, nav, budget, prefix, progress, journal):
            center = dict(candidate_id=record["candidate_id"], seed=record["seed"], branch="center",
                status="complete", numerical_resolved=True, beta=.4, task_score=.1,
                long_task_score=.2, within_window_stationary=True)
            progress.append(center)
            if len(calls) == 1:
                raise runtime.shared.TrainingNumericsError(dict(stage="backward gradients", seed=record["seed"],
                    completed_updates=1, control_value=.003))
            for branch, beta in (("kappa_minus", .38), ("kappa_plus", .42),
                                 ("eta_minus", .42), ("eta_plus", .38)):
                progress.append({**center, "branch": branch, "beta": beta})

        fixed = dict(beta_hat=.4, fitted_fisher_information=3., fisher_information=99.,
            empirical_tilt_information=99., valid=True, optimizer_state_complete=True,
            transport_cap_violation_fraction=0., family_adequate=False, model_sha256="same-origin",
            transport_boundary_fraction=0., transport_ceiling_fraction=0., family_ks=.2)
        fake_torch = SimpleNamespace(set_num_threads=lambda _: None, __version__="mock")
        original_commit = runtime._Journal.commit
        did_crash = []
        def crash_after_terminal_receipt(journal):
            if journal.active is None and len(journal.data["records"]) == 1 and not did_crash:
                did_crash.append(True)
                raise RuntimeError("crash after terminal failure receipt")
            return original_commit(journal)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runtime.shared, "_torch", return_value=fake_torch), \
                 patch.object(runtime.shared, "_select_device", return_value="mock"), \
                 patch.object(runtime, "source_hashes", return_value={"test": "fixed"}), \
                 patch.object(runtime, "_check_no_seed_reuse"), \
                 patch.object(runtime, "_pack_state", side_effect=copy.deepcopy), \
                 patch.object(runtime, "_restore_state", side_effect=lambda payload, *_: copy.deepcopy(payload)), \
                 patch.object(runtime, "_rng_state", return_value={}), \
                 patch.object(runtime, "_restore_rng"), \
                 patch.object(runtime, "resumable_origin", side_effect=origin), \
                 patch.object(runtime, "frozen_spectrum", return_value=(fixed, {})), \
                 patch.object(runtime, "model_fingerprint", return_value="same-origin"), \
                 patch.object(runtime, "resumable_kernel_scan", return_value=(np.array([.9, .8, .1]),
                     dict(status="interval", lower=6., upper=12., nonmonotone=False), {})), \
                 patch.object(runtime, "response_branches", side_effect=probes), \
                 patch.object(runtime._Journal, "commit", new=crash_after_terminal_receipt):
                with self.assertRaisesRegex(RuntimeError, "terminal failure receipt"):
                    runtime.run(cfg, directory)
                cfg["navigation"]["resume"] = True
                summary = runtime.run(cfg, directory)
                # Completed resumes are idempotent; no network or branch repeats.
                repeated = runtime.run(cfg, directory)
                self.assertEqual(repeated["optimizer_updates"], summary["optimizer_updates"])
            records = runtime._read(Path(directory) / "bank_records.json")
            manifest = runtime._read(Path(directory) / "network_manifest.json")
            self.assertEqual(summary["planned_networks"], total)
            self.assertEqual(len(records), total)
            self.assertEqual(len(calls), total)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["resume_events"], [])
            first = records[0]
            self.assertEqual(first["status"], "numerical_failure")
            self.assertEqual(first["information"], 3.)  # scalar fitted curvature, not empirical tilt
            self.assertIsNone(first["gain_eta"])
            self.assertIs(first["task_retention_passed"], False)  # observed center loss survives missing probes
            self.assertEqual(summary["completed_networks"], total - 1)
            rows = runtime.storage.read_csv(Path(directory) / "response_probes.csv")
            self.assertEqual(sum(r["status"] == "unavailable_after_numerical_failure" for r in rows), 4)

    def test_response_subset_keeps_origin_only_candidates_and_completed_resume(self):
        cfg = self.config("pilot")
        total = 9
        response_calls = []
        response_ids = {"k000_e000", "k001_e001"}
        calls = []

        def origin(local, device, eta, seed, budget, prefix, journal):
            calls.append((eta, seed))
            journal.state = dict(model=object(), seed=seed, step=80)
            journal.active["original"] = dict(beta_hat=.4, task_score=.95,
                reach_task_score=.9, within_window_ks=.01, between_window_ks=.01)
            return journal.state, journal.active["original"]

        def probes(initial, record, local, nav, budget, prefix, progress, journal):
            response_calls.append(record["candidate_id"])
            center = dict(candidate_id=record["candidate_id"], seed=record["seed"], branch="center",
                status="complete", numerical_resolved=True, beta=.4, task_score=.1,
                long_task_score=.2, within_window_stationary=True)
            progress.append(center)
            if False:
                raise runtime.shared.TrainingNumericsError(dict(stage="backward gradients", seed=record["seed"],
                    completed_updates=1, control_value=.003))
            for branch, beta in (("kappa_minus", .38), ("kappa_plus", .42),
                                 ("eta_minus", .42), ("eta_plus", .38)):
                progress.append({**center, "branch": branch, "beta": beta})

        fixed = dict(beta_hat=.4, fitted_fisher_information=3., fisher_information=99.,
            empirical_tilt_information=99., valid=True, optimizer_state_complete=True,
            transport_cap_violation_fraction=0., family_adequate=False, model_sha256="same-origin",
            transport_boundary_fraction=0., transport_ceiling_fraction=0., family_ks=.2)
        fake_torch = SimpleNamespace(set_num_threads=lambda _: None, __version__="mock")
        original_commit = runtime._Journal.commit
        did_crash = []
        def crash_after_terminal_receipt(journal):
            if False:
                did_crash.append(True)
                raise RuntimeError("crash after terminal failure receipt")
            return original_commit(journal)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runtime.shared, "_torch", return_value=fake_torch), \
                 patch.object(runtime.shared, "_select_device", return_value="mock"), \
                 patch.object(runtime, "source_hashes", return_value={"test": "fixed"}), \
                 patch.object(runtime, "_check_no_seed_reuse"), \
                 patch.object(runtime, "_pack_state", side_effect=copy.deepcopy), \
                 patch.object(runtime, "_restore_state", side_effect=lambda payload, *_: copy.deepcopy(payload)), \
                 patch.object(runtime, "_rng_state", return_value={}), \
                 patch.object(runtime, "_restore_rng"), \
                 patch.object(runtime, "resumable_origin", side_effect=origin), \
                 patch.object(runtime, "frozen_spectrum", return_value=(fixed, {})), \
                 patch.object(runtime, "model_fingerprint", return_value="same-origin"), \
                 patch.object(runtime, "resumable_kernel_scan", return_value=(np.array([.9, .8, .1]),
                     dict(status="interval", lower=6., upper=12., nonmonotone=False), {})), \
                 patch.object(runtime, "response_branches", side_effect=probes), \
                 patch.object(runtime._Journal, "commit", new=crash_after_terminal_receipt), \
                 patch.object(runtime, "validation_response_candidates", return_value=response_ids):
                summary = runtime.run(cfg, directory)
                cfg["navigation"]["resume"] = True
                summary = runtime.run(cfg, directory)
                # Completed resumes are idempotent; no network or branch repeats.
                repeated = runtime.run(cfg, directory)
                self.assertEqual(repeated["optimizer_updates"], summary["optimizer_updates"])
            records = runtime._read(Path(directory) / "bank_records.json")
            manifest = runtime._read(Path(directory) / "network_manifest.json")
            self.assertEqual(summary["planned_networks"], total)
            self.assertEqual(len(records), total)
            self.assertEqual(len(calls), total)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["resume_events"], [])
            self.assertEqual(summary["completed_networks"], total)
            self.assertEqual(set(response_calls), response_ids)
            self.assertEqual(len(response_calls), 2)
            for record in records:
                self.assertEqual(record["task_score"], .95)
                self.assertIs(record["stationary"], True)
                if record["candidate_id"] not in response_ids:
                    self.assertIsNone(record["gain_kappa"])
                    self.assertIsNone(record["task_retention_passed"])
                    self.assertEqual(record["response_status"], "not_planned_by_frozen_union")
            timing = runtime._read(Path(directory) / "pilot_timing_report.json")
            self.assertEqual(timing["successful_networks"], total)
            self.assertTrue(timing["projections"])

    def test_crash_after_numerical_forensic_finalizes_without_retry(self):
        cfg = self.config("development")
        total = 9 * 3
        calls = []

        def origin(local, device, eta, seed, budget, prefix, journal):
            calls.append((eta, seed))
            journal.state = dict(model=object(), seed=seed, step=80)
            journal.active["original"] = dict(beta_hat=.4, task_score=.95,
                reach_task_score=.9, within_window_ks=.01, between_window_ks=.01)
            return journal.state, journal.active["original"]

        def probes(initial, record, local, nav, budget, prefix, progress, journal):
            center = dict(candidate_id=record["candidate_id"], seed=record["seed"], branch="center",
                status="complete", numerical_resolved=True, beta=.4, task_score=.1,
                long_task_score=.2, within_window_stationary=True)
            progress.append(center)
            if len(calls) == 1:
                journal.state = dict(model=object(), seed=record["seed"], step=80)
                progress.clear()
                journal.commit()
                details = dict(stage="backward gradients", seed=record["seed"],
                    completed_updates=81, control_value=.003, reserved_campaign_updates=2,
                    updates_reserved_for_call=2, successful_updates_this_call=1,
                    context=dict(candidate_id=record["candidate_id"], branch="center"))
                failure_path = prefix.with_name(prefix.name + "_training_failure.json")
                details["report_path"] = str(failure_path)
                failure_path.write_text(json.dumps(details))
                raise RuntimeError("crash after numerical forensic")
            for branch, beta in (("kappa_minus", .38), ("kappa_plus", .42),
                                 ("eta_minus", .42), ("eta_plus", .38)):
                progress.append({**center, "branch": branch, "beta": beta})

        fixed = dict(beta_hat=.4, fitted_fisher_information=3., fisher_information=99.,
            empirical_tilt_information=99., valid=True, optimizer_state_complete=True,
            transport_cap_violation_fraction=0., family_adequate=False, model_sha256="same-origin",
            transport_boundary_fraction=0., transport_ceiling_fraction=0., family_ks=.2)
        fake_torch = SimpleNamespace(set_num_threads=lambda _: None, __version__="mock")
        original_commit = runtime._Journal.commit
        did_crash = []
        def crash_after_terminal_receipt(journal):
            if False:
                did_crash.append(True)
                raise RuntimeError("crash after terminal failure receipt")
            return original_commit(journal)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runtime.shared, "_torch", return_value=fake_torch), \
                 patch.object(runtime.shared, "_select_device", return_value="mock"), \
                 patch.object(runtime, "source_hashes", return_value={"test": "fixed"}), \
                 patch.object(runtime, "_check_no_seed_reuse"), \
                 patch.object(runtime, "_pack_state", side_effect=copy.deepcopy), \
                 patch.object(runtime, "_restore_state", side_effect=lambda payload, *_: copy.deepcopy(payload)), \
                 patch.object(runtime, "_rng_state", return_value={}), \
                 patch.object(runtime, "_restore_rng"), \
                 patch.object(runtime, "resumable_origin", side_effect=origin), \
                 patch.object(runtime, "frozen_spectrum", return_value=(fixed, {})), \
                 patch.object(runtime, "model_fingerprint", return_value="same-origin"), \
                 patch.object(runtime, "resumable_kernel_scan", return_value=(np.array([.9, .8, .1]),
                     dict(status="interval", lower=6., upper=12., nonmonotone=False), {})), \
                 patch.object(runtime, "response_branches", side_effect=probes), \
                 patch.object(runtime._Journal, "commit", new=crash_after_terminal_receipt):
                with self.assertRaisesRegex(RuntimeError, "numerical forensic"):
                    runtime.run(cfg, directory)
                cfg["navigation"]["resume"] = True
                summary = runtime.run(cfg, directory)
                # Completed resumes are idempotent; no network or branch repeats.
                repeated = runtime.run(cfg, directory)
                self.assertEqual(repeated["optimizer_updates"], summary["optimizer_updates"])
            records = runtime._read(Path(directory) / "bank_records.json")
            manifest = runtime._read(Path(directory) / "network_manifest.json")
            self.assertEqual(summary["planned_networks"], total)
            self.assertEqual(len(records), total)
            self.assertEqual(len(calls), total)
            self.assertEqual(manifest["status"], "complete")
            first = records[0]
            self.assertEqual(first["status"], "numerical_failure")
            self.assertEqual(first["information"], 3.)  # scalar fitted curvature, not empirical tilt
            self.assertIsNone(first["gain_eta"])
            self.assertIsNone(first["task_retention_passed"])  # uncommitted center remains unavailable
            self.assertEqual(summary["completed_networks"], total - 1)
            rows = runtime.storage.read_csv(Path(directory) / "response_probes.csv")
            self.assertEqual(sum(r["status"] == "unavailable_after_numerical_failure" for r in rows), 5)

    def test_chunk_checkpoint_resumes_exact_counters_and_rng_without_training(self):
        cfg = runtime.resolved_config(self.config("development"))
        cfg["navigation"]["checkpoint_interval_updates"] = 4
        identity = {"contract": "mock"}
        initial = dict(networks=[dict(seed=123, kappa_act=.0025, candidate_id="k000_e000", status="running")],
            active=dict(network_index=0, phase="origin"),
            elapsed_wall_seconds=0., timings={"training_seconds": 0.})
        calls = []
        rng = {"value": 7}

        def mocked_train(state, n, local, budget):
            budget.reserve(n)
            for _ in range(n):
                rng["value"] = (rng["value"] * 13 + 7) % 997
                state["value"] += rng["value"]
                state["step"] += 1
                budget.completed += 1
                budget.attempted += 1
            calls.append(n)
            if len(calls) == 3:
                raise RuntimeError("crash after an uncommitted chunk")

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runtime, "_pack_state", side_effect=copy.deepcopy), \
             patch.object(runtime, "_restore_state", side_effect=lambda value, *_: copy.deepcopy(value)), \
             patch.object(runtime, "_rng_state", side_effect=lambda: copy.deepcopy(rng)), \
             patch.object(runtime, "_restore_rng", side_effect=lambda value: rng.update(value)), \
             patch.object(runtime.shared, "train", side_effect=mocked_train):
            budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 16}})
            journal = runtime._Journal(Path(directory), cfg, budget, "mock", identity, initial)
            journal.state = {"step": 0, "value": 0}
            journal.commit()
            with self.assertRaisesRegex(RuntimeError, "uncommitted"):
                journal.train_to(16, {})
            resumed_cfg = copy.deepcopy(cfg)
            resumed_cfg["navigation"]["resume"] = True
            fresh_budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 16}})
            resumed = runtime._Journal(Path(directory), resumed_cfg, fresh_budget, "mock", identity, {})
            self.assertEqual(resumed.state["step"], 8)
            self.assertEqual(fresh_budget.completed, 8)
            resumed_generation = resumed.generation
            runtime._record_resume(resumed, SimpleNamespace(__version__="mock"), {})
            event = runtime._read(Path(directory) / "resume_events.json")["payload"]["events"][0]
            self.assertEqual((event["seed"], event["candidate_id"], event["phase"], event["optimizer_step"]),
                             (123, "k000_e000", "origin", 8))
            self.assertEqual(event["checkpoint_generation"], resumed_generation)
            self.assertIs(event["runtime_environment"]["bitwise_replay_guaranteed"], False)
            self.assertTrue(resumed.data["networks"][0]["resumed"])
            resumed.train_to(16, {})
            expected, value = 0, 7
            for _ in range(16):
                value = (value * 13 + 7) % 997
                expected += value
            self.assertEqual(resumed.state, {"step": 16, "value": expected})
            self.assertEqual(rng["value"], value)
            self.assertEqual((fresh_budget.used, fresh_budget.attempted, fresh_budget.completed), (16, 16, 16))
            self.assertEqual(sum(calls), 20)  # four physical replays; logical count remains 16
            # A fallback to checkpoint data predating the event cannot erase
            # the independent audit, and completing a resume adds no event.
            resumed.data["resume_events"] = []
            resumed.data["active"] = None
            resumed.data["networks"][0]["status"] = "complete"
            runtime._record_resume(resumed, SimpleNamespace(__version__="mock"), {})
            self.assertEqual(resumed.data["resume_events"], [event])

    def test_resume_audit_records_kernel_position_and_backend_flags_but_not_failure_retry(self):
        cfg = runtime.resolved_config(self.config("development"))
        fake_torch = SimpleNamespace(__version__="mock-cuda", version=SimpleNamespace(cuda="mock"),
            are_deterministic_algorithms_enabled=lambda: False,
            is_deterministic_algorithms_warn_only_enabled=lambda: True,
            backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=True, allow_tf32=True),
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))))
        with tempfile.TemporaryDirectory() as directory:
            journal = SimpleNamespace(out=Path(directory), cfg=cfg, identity={"test": "identity"}, state=None,
                device="cuda:0", generation=12, budget=SimpleNamespace(completed=80),
                active=dict(network_index=0, phase="kernel", kernel=dict(stream=3, part="scored", offset=2048)),
                data=dict(networks=[dict(candidate_id="k000_e000", seed=123, status="running")]))
            runtime._record_resume(journal, fake_torch, {})
            event = journal.data["resume_events"][0]
            self.assertEqual(event["kernel_cursor"], dict(stream=3, part="scored", offset=2048))
            self.assertEqual(event["optimizer_step"], 80)
            self.assertEqual(event["runtime_environment"]["device"], "cuda:0")
            self.assertIs(event["runtime_environment"]["deterministic_algorithms"], False)
            self.assertIs(event["runtime_environment"]["cudnn_benchmark"], True)
            journal.active = dict(network_index=0, phase="responses", branch="center")
            runtime._record_resume(journal, fake_torch, {("k000_e000", 123): {"failure": "terminal"}})
            self.assertEqual(journal.data["resume_events"], [event])
            envelope = runtime._read(journal.out / "resume_events.json")
            envelope["payload"]["identity"] = {"test": "different"}
            runtime.write_json(journal.out / "resume_events.json", envelope)
            with self.assertRaisesRegex(RuntimeError, "audit identity or digest"):
                runtime._record_resume(journal, fake_torch, {})

    def test_kernel_stream_restart_matches_existing_frozen_probe_without_training(self):
        torch = runtime.shared._torch()

        class FrozenToy:
            def state_dict(self):
                return {}

            def hidden_states(self, values, initial_state=None, return_state=False):
                hidden = torch.zeros((1, 2)) if initial_state is None else initial_state
                rows = []
                for index in range(values.shape[1]):
                    current = values[:, index, :1]
                    hidden = .4 * hidden + torch.cat((current, torch.tanh(current)), dim=1)
                    rows.append(hidden)
                states = torch.stack(rows, dim=1)
                return (states, hidden) if return_state else states

        cfg = runtime.resolved_config(self.config("development"))
        base = {**cfg["shared"], "kernel_taus": [2, 3], "kernel_warmup_times": 1,
            "kernel_history_steps": 8, "kernel_train_samples": 7, "kernel_test_samples": 9,
            "kernel_test_replicates": 2, "kernel_chunk_steps": 2, "kernel_ridge": .01,
            "kernel_fit_replicates": 1, "kernel_fit_stream_ids": [0],
            "task_design": {**cfg["shared"]["task_design"], "burnin_input_steps": 1}}
        cfg["shared"] = base
        cfg["navigation"]["checkpoint_interval_forward_chunks"] = 1
        state = dict(seed=123, device="cpu", model=FrozenToy())
        initial = dict(networks=[dict(seed=123, kappa_act=.0025)], active=dict(network_index=0, phase="kernel"),
            elapsed_wall_seconds=0., kernel_forward_steps=0, timings={"kernel_seconds": 0.})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = runtime.response.kernel_scan(state, base, root / "expected", return_details=True)
            budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 0}})
            journal = runtime._Journal(root, cfg, budget, "cpu", {"contract": "test"}, initial)
            original_commit = journal.commit
            def crash_commit():
                original_commit()
                if journal.generation == 5:
                    raise RuntimeError("simulated forward crash")
            journal.commit = crash_commit
            with self.assertRaisesRegex(RuntimeError, "forward crash"):
                runtime.resumable_kernel_scan(state, base, root / "actual", journal)
            cfg["navigation"]["resume"] = True
            restored = runtime._Journal(root, cfg, budget, "cpu", {"contract": "test"}, {})
            actual = runtime.resumable_kernel_scan(state, base, root / "actual", restored)
            np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=0)
            self.assertEqual(actual[1], expected[1])
            np.testing.assert_allclose(actual[2]["scores"], expected[2]["scores"], rtol=0, atol=0)
            self.assertEqual(restored.data["kernel_forward_steps"], 3 * 4 + 7 + 2 * 9)
            self.assertEqual(budget.completed, 0)

    def test_restart_payload_preserves_optimizer_actuator_and_rng_without_updates(self):
        torch = runtime.shared._torch()
        from collections import deque
        def make_state(_cfg=None, device="cpu", eta=.009, seed=123):
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            actuator = SimpleNamespace(model=model, eta_g=eta, kappa_act=.0025,
                generator=torch.Generator().manual_seed(seed), _zeta_pre_optimizer=None,
                n_hits=2, n_values=10, increment_snapshots=deque([np.array([.1, .2])], maxlen=3))
            return dict(model=model, optimizer=optimizer, actuator=actuator, step=7, seed=seed,
                device=device, cohort=np.ones(2, bool), previous=np.zeros(2, bool),
                gradient_history=[(7, 2., 1., False)])
        state = make_state()
        for parameter in state["model"].parameters():
            state["optimizer"].state[parameter] = dict(step=torch.tensor(7.), exp_avg=torch.ones_like(parameter),
                                                       exp_avg_sq=torch.full_like(parameter, 2.))
        state["actuator"].kappa_act = .005
        torch.randn(9, generator=state["actuator"].generator)
        payload = runtime._pack_state(state)
        with patch.object(runtime.shared, "new_state", side_effect=make_state):
            restored = runtime._restore_state(payload, {}, "cpu")
        self.assertEqual(runtime.model_fingerprint(state["model"]), runtime.model_fingerprint(restored["model"]))
        self.assertEqual(restored["step"], 7)
        self.assertEqual(restored["actuator"].kappa_act, .005)
        self.assertEqual(restored["actuator"].n_hits, 2)
        self.assertEqual(restored["actuator"].increment_snapshots.maxlen, 3)
        self.assertTrue(torch.equal(torch.randn(5, generator=state["actuator"].generator),
                                    torch.randn(5, generator=restored["actuator"].generator)))
        for entry in restored["optimizer"].state.values():
            self.assertEqual(float(entry["step"]), 7.)
            self.assertTrue(torch.equal(entry["exp_avg"], torch.ones_like(entry["exp_avg"])))
        self.assertEqual(restored["gradient_history"], state["gradient_history"])

    def test_failure_counter_recovery_does_not_depend_on_branch_local_step(self):
        budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 2000}})
        budget.used, budget.completed, budget.attempted = 1020, 1000, 1002
        # Two prior failed attempts left 20 unused reservations. Since the
        # fallback checkpoint, a prior branch completed 200 updates and the
        # failing branch completed 30 of a newly reserved 100-update call.
        details = dict(reserved_campaign_updates=1320, updates_reserved_for_call=100,
                       successful_updates_this_call=30, completed_updates=1894,
                       context={"branch": "eta_plus"})
        self.assertEqual(runtime._recovered_failure_budget(budget, details),
                         dict(used=1320, completed=1230, attempted=1233))
        for changed in (dict(successful_updates_this_call=100), dict(reserved_campaign_updates=1000),
                        dict(updates_reserved_for_call=None)):
            with self.subTest(changed=changed), self.assertRaisesRegex(RuntimeError, "forensic"):
                runtime._recovered_failure_budget(budget, {**details, **changed})

    def test_metadata_only_initialization_can_resume_but_orphan_progress_cannot(self):
        cfg = runtime.resolved_config(self.config("pilot"))
        cfg["navigation"]["resume"] = True
        data = dict(networks=[], active=None, elapsed_wall_seconds=0., timings={})
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runtime, "_rng_state", return_value={}):
            root = Path(directory)
            budget = runtime.shared.Budget({"budget": {"maximum_optimizer_updates": 0}})
            recovered = runtime._Journal(root / "metadata_only", cfg, budget, "mock", {"test": "identity"}, copy.deepcopy(data))
            self.assertTrue(recovered.data["metadata_only_initialization_recovered"])
            self.assertGreater(recovered.generation, 0)
            orphan = root / "orphan"
            orphan.mkdir()
            runtime.write_json(orphan / "network_manifest.json", dict(status="running"))
            with self.assertRaisesRegex(ValueError, "simulation evidence"):
                runtime._Journal(orphan, cfg, budget, "mock", {"test": "identity"}, copy.deepcopy(data))

    def test_partial_initial_metadata_is_completed_without_starting_training(self):
        config = self.config("pilot")
        resolved = runtime.resolved_config(config)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            runtime.write_json(out / "resolved_config.json", runtime._clean(resolved))
            config["navigation"]["resume"] = True
            with patch.object(runtime, "_run_bank", return_value={"status": "mock"}), \
                 patch.object(runtime.shared, "_torch", side_effect=AssertionError("metadata recovery imported torch")):
                runtime.run(config, out)
            for filename in ("source_hashes.json.gz", "planned_budget.json.gz", "candidates.json.gz"):
                self.assertTrue((out / filename).exists())

    def test_window_measurement_uses_shared_computation_and_atomic_archive(self):
        arrays = {"tau_all": np.array([1., 2., 3.]), "valid": np.array([True, False, True])}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runtime.response, "observe", return_value=({"valid": True}, arrays)) as observe:
            path = Path(directory) / "window.npz"
            row, returned = runtime.observe_window({}, {}, None, path)
            self.assertIsNone(observe.call_args.args[-1])
            self.assertTrue(row["valid"])
            self.assertIs(returned, arrays)
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["tau_all"], arrays["tau_all"])
                np.testing.assert_array_equal(archive["valid"], arrays["valid"])
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_pilot_and_selective_budget_are_explicit(self):
        cfg = runtime.resolved_config(self.config("pilot"))
        pilot = runtime.phase_seeds(cfg, "pilot")
        self.assertEqual(len(pilot), 1)
        self.assertFalse(set(pilot) & set(runtime.phase_seeds(cfg, "development")))
        self.assertFalse(set(pilot) & set(runtime.phase_seeds(cfg, "validation")))
        budget = runtime.planned_budget(cfg, response_candidate_count=3)
        self.assertEqual(budget["by_stage"]["validation"], 24 * (9 * 80 + 3 * 5 * 32))
        self.assertEqual(budget["by_stage"]["pilot"], 9 * (80 + 5 * 32))
        self.assertEqual(budget["optimizer_updates_per_additional_validation_seed"], 9 * 80 + 3 * 5 * 32)
        frozen = {"payload": {"frozen": {"development": {"candidates": [dict(candidate_id="a", admissible=True)]},
            "selections": [dict(predicted_feasible=True, selected_candidate_id="b")], "comparators": {}}}}
        self.assertEqual(runtime.validation_response_candidates(frozen, []), {"a", "b"})

    def test_reserved_seed_reuse_is_rejected(self):
        cfg = runtime.resolved_config(self.config())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior = root / "prior"
            prior.mkdir()
            (prior / "network_manifest.json").write_text(json.dumps(dict(networks=[dict(seed=123, status="not_started")])))
            cfg["navigation"]["archive_root"] = str(root)
            with self.assertRaisesRegex(ValueError, "already reserved"):
                runtime._check_no_seed_reuse(cfg, root / "new", [123])
            (prior / "network_manifest.json").write_text(json.dumps(dict(networks=[dict(seed=23)],
                rng_seed_intervals=[dict(seed=23, role="training", start=123, end=130)])))
            with self.assertRaisesRegex(ValueError, "RNG role initialization overlaps"):
                runtime._check_no_seed_reuse(cfg, root / "new", [123])

    def test_floor_aware_jacobian_matches_autograd_without_training(self):
        torch = runtime.shared._torch()
        model = SimpleNamespace(
            gate_floor=.2, w_gate=torch.tensor([[.3], [-.2]], dtype=torch.float64),
            u_gate=torch.tensor([[.1, -.2], [.3, .1]], dtype=torch.float64),
            gate_logit=torch.tensor([-.8, .2], dtype=torch.float64),
            w_in=torch.tensor([[.4], [.1]], dtype=torch.float64),
            w_rec=torch.tensor([[.2, -.1], [.05, .3]], dtype=torch.float64),
            bias=torch.tensor([.1, -.2], dtype=torch.float64))
        h = torch.tensor([[.2, -.1]], dtype=torch.float64, requires_grad=True)
        x = torch.tensor([[.3]], dtype=torch.float64)
        direction = torch.tensor([[.4, -.5]], dtype=torch.float64)

        def step(hidden):
            raw = torch.sigmoid(x @ model.w_gate.T + hidden @ model.u_gate.T + model.gate_logit)
            gate = model.gate_floor + (1 - model.gate_floor) * raw
            candidate = torch.tanh(x @ model.w_in.T + hidden @ model.w_rec.T + model.bias)
            return (1 - gate) * hidden + gate * candidate

        actual_state, actual_jvp = runtime._diag_gate_step(model, h, x, direction)
        expected_state, expected_jvp = torch.autograd.functional.jvp(step, h, direction)
        self.assertTrue(torch.allclose(actual_state, expected_state, atol=1e-12))
        self.assertTrue(torch.allclose(actual_jvp, expected_jvp, atol=1e-12))


if __name__ == "__main__":
    unittest.main()
