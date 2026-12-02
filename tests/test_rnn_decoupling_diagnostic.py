"""Autonomy, paired response arithmetic and failure-aware diagnostic reporting."""

import contextlib
import hashlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from diagnostics import rnn_decoupling as diagnostic
from rstlib.analysis import plot_rnn_decoupling as analysis
from rstlib.analysis.rnn_population_review import _legacy_tail_count
from rstlib.core.measurement import truncated_pareto_fisher
from rstlib.core.decoupling_inference import (
    missing_sign_bounds, missing_sign_sensitivity, plan, primary_time, replica_seed, seed_ranges_overlap, sign_p,
)


def tiny_config():
    cfg = diagnostic.configuration(device="cpu")
    cfg.update(hidden_size=16, train_steps=2, control_values=[.003,.009,.081],
               measurement_steps=4, response_times=[4,8,12], primary_response_time=8, batch_size=2,
               probe_batch_size=2, probe_scored_steps=8, scored_input_steps=8,
               rayleigh_samples=4, minimum_active_units=4, minimum_tail_units=4, bootstrap=30)
    cfg["task_design"] = diagnostic.task_design(cfg)
    cfg["task_design"]["burnin_input_steps"] = 4
    cfg["budget"] = dict(maximum_optimizer_updates=3*2*(2+8+6*12))
    return cfg


def known_rows(cfg):
    rows = []
    for c in range(len(cfg["control_values"])):
        for r in range(cfg["replicas"]):
            beta = .5-.1*c+.001*r
            gain = -.3+.08*c
            for t in cfg["response_times"]:
                branches = [("center",0.), ("sham",cfg["sham_step"])]
                branches += [(f"a{a}_{s:+d}",a*s) for a in cfg["amplitudes"] for s in (-1,1)]
                for branch,kick in branches:
                    rows.append(dict(control_index=c, replica=r, elapsed_updates=t, branch=branch,
                        valid=True, beta_hat=beta+gain*kick, tau_q95=100*2**c,
                        empirical_tilt_information=1+c, fitted_fisher_information=truncated_pareto_fisher(beta,10,120000)))
    return rows


class DiagnosticArithmeticTests(unittest.TestCase):
    def test_legacy_tail_count_preserves_neuron_identity_across_snapshots(self):
        # Two in-window neurons, each repeated in three identical snapshots.
        tau = np.tile([5., 20., 80., 200.], (3, 1))
        self.assertAlmostEqual(_legacy_tail_count(tau, 10., 100.), 2.)
        self.assertIsNone(_legacy_tail_count(tau, 300., 400.))

    def test_registered_bootstrap_replays_retired_metric_in_its_original_slot(self):
        cfg = tiny_config()
        cfg["replicas"] = 8
        rows = known_rows(cfg)
        for row in rows:
            row["n_eff_independent_units"] = 100 + row["replica"]
            row["lambda_central_ratio"] = 1 + row["replica"]**2
        current = analysis.summarize(analysis.response_table(rows, cfg), cfg)["cells"][0]["metrics"]
        replay = analysis.response_table(rows, cfg, legacy_effective_count=True)
        historical = analysis.summarize(replay, cfg)["cells"][0]["metrics"]
        self.assertNotIn("n_eff_independent_units", current)
        self.assertEqual(historical["n_eff_independent_units"]["mean"], 103.5)
        np.testing.assert_allclose(historical["lambda_central_ratio"]["ci"], [11.240625, 31.675])
        np.testing.assert_allclose(current["lambda_central_ratio"]["ci"], [7.953125, 28.165625])

    def test_own_configs_and_budget_no_campaign_or_external_input(self):
        a, b = diagnostic.configuration(), diagnostic.configuration("full")
        self.assertEqual(a["budget"]["maximum_optimizer_updates"], 5248)
        self.assertEqual(b["budget"]["maximum_optimizer_updates"], 2081792)
        self.assertEqual(b["replicas"], 32)
        self.assertEqual(primary_time(b), 800)
        self.assertNotEqual(b["seed"], 202609210)
        self.assertFalse(a["adaptive_readouts"])
        self.assertEqual(a["task_time_constant"], a["reach_task_time_constant"])
        self.assertNotIn("calibration_source", a)
        self.assertNotIn("preparation_bank", a)
        a["control_values"].clear()
        self.assertEqual(len(diagnostic.configuration()["control_values"]), 4)
        with self.assertRaises(ValueError): diagnostic.configuration("unknown")

    def test_signed_gain_and_average_kl_constant(self):
        cfg = tiny_config()
        responses = analysis.response_table(known_rows(cfg), cfg)
        row = responses[0]
        self.assertAlmostEqual(row["signed_gain"], -.3)
        self.assertAlmostEqual(row["signed_asymmetry"], 0.)
        self.assertAlmostEqual(row["local_prediction"], .5*row["fitted_fisher_information"]*.3**2*.04**2)
        self.assertAlmostEqual(row["fitted_motion"]/row["local_prediction"], 1., delta=.001)
        self.assertLess(row["sham_motion"], row["fitted_motion"]*1e-6)
        bad = known_rows(cfg)
        with self.assertRaises(ValueError): analysis.response_table(bad+[bad[0]], cfg)

    def test_missing_pairs_cannot_pass_by_complete_case_selection(self):
        cfg = tiny_config()
        cfg["replicas"] = 8
        rows = known_rows(cfg)
        full = analysis.summarize(analysis.response_table(rows,cfg),cfg)
        self.assertTrue(all(x["p_holm"] < .05 for x in full["contrasts"]))
        rows = [r for r in rows if not(r["control_index"] == 0 and r["replica"] == 0)]
        missing = analysis.summarize(analysis.response_table(rows,cfg),cfg)
        self.assertTrue(all(x["p_sign"] is None for x in missing["contrasts"]))
        self.assertTrue(all(x["mean_difference"]["n_planned"] == 8 for x in missing["contrasts"]))
        self.assertTrue(all(x["mean_difference"]["n_finite"] == 7 for x in missing["contrasts"]))

    def test_no_folded_noise_and_all_unresolved_reportable(self):
        cfg = tiny_config()
        responses = analysis.response_table(known_rows(cfg),cfg)
        for row in responses:
            row["signed_gain"] = .1 if row["replica"] else -.1
        cell = analysis.summarize(responses,cfg)["cells"][0]
        self.assertEqual(cell["gain_magnitude"]["mean"], 0.)
        self.assertEqual(cell["gain_magnitude"]["ci"][0], 0.)
        self.assertEqual(cell["gain_direction_status"], "bounded_unresolved")
        empty = analysis.summarize(analysis.response_table([],cfg),cfg)
        self.assertTrue(all(x["p_sign"] is None for x in empty["contrasts"]))
        self.assertIsNone(empty["cells"][0]["gain_magnitude"]["mean"])

    def test_provenance_includes_computation_and_analysis(self):
        hashes = diagnostic.source_hashes()
        for name in ("diagnostics/rnn_decoupling.py", "rstlib/core/measurement.py",
                     "rstlib/analysis/plot_rnn_decoupling.py", "rstlib/experiments/decoupling_rnn.py",
                     "rstlib/core/decoupling_inference.py"):
            self.assertEqual(len(hashes[name]), 64)

    def test_exact_missing_sign_envelope_includes_ties_and_all_missing(self):
        for pos, neg, tied, missing in ((7,0,0,1), (2,1,1,3), (0,0,0,4), (1,4,2,2)):
            expected = max(sign_p(pos+values.count(1), neg+values.count(-1))
                           for values in itertools.product((-1,0,1), repeat=missing))
            self.assertEqual(missing_sign_bounds(pos,neg,tied,missing)["p_worst"], expected)
        self.assertEqual(missing_sign_sensitivity([1.]*7+[None])["p_worst"], .0703125)
        self.assertEqual(missing_sign_sensitivity([1.]*15+[None])["p_worst"], .000518798828125)
        self.assertEqual(missing_sign_sensitivity([0.,float("nan")])["n_tied"],1)

    def test_planning_joint_bound_and_fixed_resolution_fraction(self):
        full = plan(diagnostic.configuration("full"))
        chosen = full["selected_scenario"]
        self.assertEqual(chosen["required_resolved"],29)
        self.assertEqual(chosen["adverse_missing"],3)
        self.assertAlmostEqual(chosen["joint_power_lower_bound"], .8088, places=4)
        twenty = next(r for r in full["scenarios"] if r["replicas"]==20 and r["favorable_sign_probability"]==.9)
        self.assertEqual(twenty["required_resolved"],18)
        self.assertLess(twenty["joint_power_lower_bound"], .8)

    def test_replica_minibatch_seed_ranges_are_disjoint(self):
        cfg = diagnostic.configuration("full")
        span = cfg["train_steps"]+2*cfg["measurement_steps"]+max(cfg["response_times"])
        seeds = [replica_seed(cfg,r) for r in range(cfg["replicas"])]
        self.assertTrue(all(b-a > span for a,b in zip(seeds,seeds[1:])))
        legacy = dict(cfg)
        legacy.pop("replica_seed_stride")
        self.assertEqual(replica_seed(legacy,3),cfg["seed"]+3)
        shifted = {**cfg,"seed":cfg["seed"]+40}
        self.assertTrue(seed_ranges_overlap(cfg,shifted))

    def test_common_horizon_and_legacy_contract_are_not_reinterpreted(self):
        cfg = tiny_config()
        cfg["replicas"] = 8
        rows = known_rows(cfg)
        for row in rows:
            if row["elapsed_updates"] == 12 and row["control_index"] == 0:
                row["valid"] = False
        fresh = analysis.summarize(analysis.response_table(rows,cfg),cfg)
        self.assertTrue(fresh["contrasts"][0]["complete"])
        self.assertEqual(fresh["primary_response_time"],8)
        legacy = dict(cfg)
        legacy.pop("inference_contract")
        old = analysis.summarize(analysis.response_table(rows,legacy),legacy)
        self.assertFalse(old["contrasts"][0]["complete"])
        self.assertNotIn("primary_response_time",old)
        cfg["primary_response_time"] = 9
        with self.assertRaises(ValueError): analysis.summarize([],cfg)

    def test_endpoint_availability_not_global_law_validity(self):
        cfg = tiny_config()
        rows = known_rows(cfg)
        for row in rows:
            if row["branch"] == "center" and row["control_index"] == 0:
                row.update(valid=False, tilt_resolved=True, q95_resolved=True)
        summary = analysis.summarize(analysis.response_table(rows,cfg),cfg)
        self.assertFalse(summary["contrasts"][0]["complete"])
        self.assertTrue(summary["contrasts"][1]["complete"])
        self.assertTrue(summary["contrasts"][2]["complete"])

    def test_worst_case_signs_do_not_override_reliability_or_smoke_scope(self):
        cfg = tiny_config()
        cfg.update(replicas=20, profile="full")
        rows = [r for r in known_rows(cfg) if r["replica"] >= 4]
        summary = analysis.summarize(analysis.response_table(rows,cfg),cfg)
        self.assertTrue(all(r["p_worst_holm"] < .05 for r in summary["contrasts"]))
        self.assertFalse(summary["primary_contrasts_supported"])
        cfg["profile"] = "smoke"
        summary = analysis.summarize(analysis.response_table(known_rows(cfg),cfg),cfg)
        self.assertTrue(all(r["direction_supported"] for r in summary["contrasts"]))
        self.assertFalse(summary["primary_contrasts_supported"])


class DiagnosticExecutionTests(unittest.TestCase):
    def test_measure_keeps_empirical_endpoints_when_beta_is_out_of_range(self):
        torch = diagnostic.shared._torch()
        cfg = tiny_config()
        cfg["decoupling_population"] = "gradient_median_subset"
        state = dict(device="cpu", seed=cfg["seed"], model=lambda x: torch.zeros((2,8,1)))
        row = dict(numerical_resolved=False, optimizer_state_complete=True,
                   numerical_failure="beta_unresolved", beta_hat=1e-12)
        arrays = dict(tau_all=np.tile([20.,40.,80.,160.],(4,1)), mask_active=np.ones(4,dtype=bool))
        with patch.object(diagnostic.shared,"measure",return_value=(row,arrays)), \
             patch.object(diagnostic.shared,"batch",return_value=(torch.zeros((2,8,1)),torch.zeros((2,8,2)))):
            measured = diagnostic.measure(state,cfg,None,Path("unused"))
        self.assertFalse(measured["valid"])
        self.assertTrue(measured["q95_resolved"])
        self.assertTrue(measured["tilt_resolved"])
        self.assertGreater(measured["empirical_tilt_information"],0.)
        self.assertEqual(measured["measurement_status"],"law_parameter_out_of_range")

    def test_fresh_run_report_and_raw_arrays_without_campaign(self):
        cfg = tiny_config()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            metadata = diagnostic.run(cfg,root)
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["completed_updates"], 492)
            self.assertEqual(metadata["n_windows"], 120)
            fingerprint = hashlib.sha256((root/"windows.csv").read_bytes()).hexdigest()
            summary = analysis.analyze(root)
            self.assertEqual(summary["n_planned_networks"], 6)
            self.assertEqual(hashlib.sha256((root/"windows.csv").read_bytes()).hexdigest(), fingerprint)
            self.assertTrue((root/"rnn_decoupling.png").is_file())
            self.assertFalse(list(root.glob("*.pdf")))
            self.assertTrue((root/"rnn_decoupling_timecourses.png").is_file())
            self.assertTrue((root/"planning.json").is_file())
            report = (root/"report.md").read_text()
            self.assertIn("not an independent estimator test",report)
            self.assertIn("not a linearity certificate",report)
            with self.assertRaises(FileExistsError): diagnostic.run(cfg,root)
            next((root/"spectra").glob("*.npz")).unlink()
            with self.assertRaisesRegex(ValueError,"spectrum artifact"): analysis.analyze(root)

    def test_failure_retained_and_next_network_unchanged(self):
        cfg = tiny_config()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            healthy, failed = Path(tmp)/"healthy", Path(tmp)/"failed"
            diagnostic.run(cfg,healthy)
            original = diagnostic.shared.train
            def fail_origin(state,n,config,budget):
                if state["seed"] == cfg["seed"] and state["actuator"].eta_g == cfg["control_values"][0]:
                    raise diagnostic.shared.TrainingNumericsError(dict(stage="injected test", seed=state["seed"],
                        completed_updates=0, control_value=state["actuator"].eta_g))
                return original(state,n,config,budget)
            with patch.object(diagnostic.shared,"train",side_effect=fail_origin):
                diagnostic.run(cfg,failed)
            summary = analysis.analyze(failed)
            self.assertEqual(summary["n_failures"],1)
            self.assertTrue(all(r["p_sign"] is None for r in summary["contrasts"]))
            for path in (failed/"spectra").glob("c0_r1*.npz"):
                with np.load(path) as a, np.load(healthy/"spectra"/path.name) as b:
                    for key in a.files: np.testing.assert_array_equal(a[key],b[key])

    def test_cli_always_logs_both_streams_and_auto_analyzes(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)/"run"
            with patch.object(diagnostic,"configuration",return_value=tiny_config()):
                diagnostic.main(["--output-dir",str(root),"--device","cpu"])
            self.assertIn("[exit] status=0",(root/"run.log").read_text())
            self.assertTrue((root/"report.md").is_file())
            with patch.object(diagnostic,"run",side_effect=RuntimeError("programming failure")):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    diagnostic.main(["--output-dir",str(Path(tmp)/"error")])
            log = (Path(tmp)/"error"/"run.log").read_text()
            self.assertIn("programming failure",log)
            self.assertIn("[exit] status=1",log)

    def test_plan_only_never_trains_or_creates_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"unused"
            output = io.StringIO()
            with patch.object(diagnostic,"run") as run, contextlib.redirect_stdout(output):
                diagnostic.main(["--profile","full","--plan-only","--output-dir",str(root)])
            run.assert_not_called()
            self.assertFalse(root.exists())
            self.assertEqual(json.loads(output.getvalue())["planned_seeds"],32)

    def test_replication_refuses_development_and_archived_seed_overlap_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = diagnostic.configuration("full",seed=202609210)
            with self.assertRaisesRegex(ValueError,"development"):
                diagnostic.run(cfg,root/"new")
            cfg["seed"] += 40
            with self.assertRaisesRegex(ValueError,"development"):
                diagnostic.run(cfg,root/"new")
            cfg = diagnostic.configuration("full")
            for name in ("rnn_decoupling_full_previous", "exp1_decoupling_full",
                         "exp1_decoupling_full_previous"):
                with self.subTest(name=name):
                    old = root/name
                    old.mkdir()
                    (old/"resolved_config.json").write_text(json.dumps(cfg))
                    with self.assertRaisesRegex(ValueError,"overlap"):
                        diagnostic.run(cfg,root/"new")
                    (old/"resolved_config.json").unlink()
                    old.rmdir()
            self.assertFalse((root/"new").exists())


if __name__ == "__main__":
    unittest.main()
