"""Prospective holding endpoints, independent streams, and artifact execution."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from rstlib.core import rnn_holding as h
from rstlib.experiments import rnn_response as campaign
from rstlib.experiments import rnn_command as shared
from rstlib.analysis import rnn_holding as analysis
from rstlib.profiles import load_profile
from test_rnn_response import tiny_campaign


def config():
    c=tiny_campaign()
    c["rnn_arm"].update(command_hold_blocks=3, blocks_per_phase=4, prediction_margin_blocks=1,
        scientific_interpretation=h.OFFLINE_REVIEW,
        network_seed_stride=100000, response_aggregation="median", measurement_tau_min=.1,
        measurement_tau_max=1e8, family_ks_tolerance=.99, max_lambda_central_ratio=1e9,
        max_boundary_hit_fraction=.99)
    return c


class HoldingCoreTests(unittest.TestCase):
    def setUp(self):
        self.cfg=campaign.resolved_config(config())
        self.base=dict(valid=True,task_score=.9)
        self.rows=[dict(block=i,observation_status="inside",symmetric_kl=.001,short_score=.89)
                   for i in range(1,8)]

    def test_joint_success_needs_every_hold_observation_and_task(self):
        self.assertTrue(h.joint_endpoint(self.rows,self.base,self.cfg)["joint_success"])
        self.rows[5]["observation_status"]="outside"
        self.assertFalse(h.joint_endpoint(self.rows,self.base,self.cfg)["joint_success"])
        self.rows[5]["observation_status"]="inside"
        self.rows[5]["short_score"] = .84
        self.assertFalse(h.joint_endpoint(self.rows,self.base,self.cfg)["joint_success"])

    def test_acquisition_survives_missing_later_hold(self):
        result=h.joint_endpoint(self.rows[:5],self.base,self.cfg)
        self.assertTrue(result["acquisition_event"])
        self.assertEqual(result["acquisition_blocks"],2)
        self.assertIsNone(result["joint_success"])

    def test_known_failure_dominates_missing_and_turnover_alone_is_not_loss(self):
        self.rows[4]["observation_status"]="regime_lost"
        result=h.joint_endpoint(self.rows[:5],self.base,self.cfg)
        self.assertFalse(result["joint_success"])
        row=dict(valid=True,symmetric_kl=.001,window_turnover=.8)
        self.assertEqual(h.observation_state(row,.5,self.cfg),"inside")

    def test_finite_boundary_departure_is_outcome_not_missing(self):
        row=dict(valid=False,numerical_failure="beta_unresolved",beta_hat=0.0)
        self.assertEqual(h.observation_state(row,.5,self.cfg),"regime_lost")
        row["numerical_failure"]="insufficient_distinct_tail_units"
        self.assertEqual(h.observation_state(row,.5,self.cfg),"unresolved")
        row.update(numerical_failure="beta_unresolved",beta_hat=np.nan)
        self.assertEqual(h.observation_state(row,.5,self.cfg),"unresolved")

    def test_arrival_before_missing_is_known_but_gap_leaves_time_interval(self):
        row=h.arrival_endpoint(self.rows[:2],self.cfg)
        self.assertTrue(row["event"])
        self.assertTrue(row["time_exact"])
        row=h.arrival_endpoint(self.rows[1:4],self.cfg)
        self.assertTrue(row["event"])
        self.assertFalse(row["time_exact"])

    def test_no_hits_is_censored_only_if_deadline_observed(self):
        for r in self.rows: r.update(observation_status="outside",symmetric_kl=.1)
        self.assertFalse(h.arrival_endpoint(self.rows,self.cfg)["event"])
        self.assertIsNone(h.arrival_endpoint(self.rows[:2],self.cfg)["event"])

    def test_seed_streams_do_not_overlap_and_invalid_stride_refused(self):
        a=set(h.campaign_seeds(self.cfg,"fit"));b=set(h.campaign_seeds(self.cfg,"validation"))
        self.assertFalse(a&b)
        c=config();c["rnn_arm"]["network_seed_stride"]=1
        with self.assertRaisesRegex(ValueError,"overlap"): campaign.resolved_config(c)

    def test_budget_counts_both_modes_both_strategies_and_two_budgets(self):
        self.assertEqual(self.cfg["budget"]["by_stage"]["commands"],6*3*7*4)
        full=campaign.resolved_config(load_profile("full"))
        self.assertAlmostEqual(full["rate_per_actuator_time_realized"],.08)
        self.assertEqual(full["command_hold_blocks"],12)
        self.assertEqual(full["blocks_per_phase"],16)

    def test_joint_power_not_old_acquisition_power(self):
        self.assertAlmostEqual(h.paired_joint_power(20,2)["power"],.6210194937506097)
        self.assertGreater(h.paired_joint_power(24,2)["power"],.8)

    def test_replay_allows_roundoff_but_not_changed_structure_or_values(self):
        archived=[dict(block=2, symmetric_kl=.045402513817252466)]
        actual=[dict(block=2, symmetric_kl=.04540251381725243)]
        self.assertTrue(analysis.replay_equal(actual, archived, .01))
        self.assertFalse(analysis.replay_equal(actual, [], .01))
        self.assertFalse(analysis.replay_equal(actual, [dict(block=3,symmetric_kl=actual[0]["symmetric_kl"])], .01))
        self.assertFalse(analysis.replay_equal(actual, [dict(block=2,symmetric_kl=.046)], .01))
        self.assertFalse(analysis.replay_equal(True, 1, .01))
        self.assertFalse(analysis.replay_equal(2, 2.0, .01))
        self.assertFalse(analysis.replay_equal(float("nan"), float("nan"), .01))

    def test_replay_rejects_roundoff_crossing_a_decision_boundary(self):
        inside=[dict(block=2,symmetric_kl=.01)]
        outside=[dict(block=2,symmetric_kl=float(np.nextafter(.01,np.inf)))]
        self.assertFalse(analysis.replay_equal(inside,outside,.01))
        self.assertFalse(analysis.replay_equal(dict(qualified=True),dict(qualified=False),.01))

    def test_budget_ladder_freezes_first_success_and_records_failures(self):
        frozen=dict(selection=dict(nomination_available=True,
            rsb=dict(control_index=0,beta=.5,control_value=.009),
            fisher=dict(control_index=1,beta=.1,control_value=.081)),
            models={str(i):dict(usable=True,times=[4,8,12,16],gains=[-1.]*4,drifts=[0.]*4) for i in range(2)})
        # Known forecasts isolate the selection rule from the feedback dynamics.
        def forecast(*args,**kwargs):
            c=args[6]
            kl=.001 if c["max_log_step"] >= self.cfg["max_log_step"]*4 else .1
            return [dict(block=i,symmetric_kl=kl) for i in range(1,5)]
        with patch.object(h,"predict_outward",side_effect=forecast):
            result=h.budget_schedule(frozen,self.cfg)
        self.assertEqual(result["secondary"]["multiplier"],4)
        self.assertEqual([r["qualified"] for r in result["candidates"]],[False,True,True])
        frozen["models"]["1"]["usable"]=False
        self.assertIsNone(h.budget_schedule(frozen,self.cfg)["secondary"])

    def test_missing_sensitivity_keeps_fixed_denominator(self):
        cfg={**self.cfg,"evaluation_seeds":24}
        seeds=h.campaign_seeds(cfg,"validation")
        endpoints={("primary",s,strategy,"on"):dict(joint_success=strategy=="rsb")
                   for s in seeds[:-2] for strategy in ("rsb","fisher")}
        r=analysis.contrast(endpoints,seeds,"primary","joint_success",cfg)
        self.assertEqual(r["n_resolved"],22)
        self.assertEqual(r["n_planned"],24)
        self.assertNotIn("supported",r)
        self.assertEqual(r["n_unknown"],2)
        self.assertLess(r["missing_outcome_sensitivity"]["worst_case_two_sided_p"],.05)
        self.assertEqual(r["missing_outcome_sensitivity"]["adverse_assignment"]["fisher_only"],2)


class HoldingSummaryTests(unittest.TestCase):
    """Nullable command measurements must not abort a completed path."""

    def setUp(self):
        self.cfg = {**campaign.resolved_config(config()), "command_budget": "primary"}
        self.base = dict(seed=123, beta_hat=.5, valid=True, task_score=.9,
                         reach_task_score=.8)
        self.rows = [dict(block=i, observation_status="inside", symmetric_kl=.001*i,
                          valid=True, short_score=.89, long_score=.8, control_energy=.01*i)
                     for i in range(1, 8)]

    def test_complete_finite_summary_is_unchanged(self):
        trial = campaign.hold_trial(self.base, "rsb", "on", self.rows, self.cfg)
        self.assertAlmostEqual(trial["command_tracking_kl_auc"], .004)
        self.assertAlmostEqual(trial["hold_max_kl"], .007)
        self.assertTrue(trial["joint_success"])

    def test_unavailable_kl_is_not_dropped_or_imputed(self):
        for missing in (None, float("nan"), float("inf"), -float("inf")):
            with self.subTest(missing=missing):
                rows = [dict(row) for row in self.rows]
                rows[5].update(symmetric_kl=missing, valid=False,
                               observation_status="unresolved")
                trial = campaign.hold_trial(self.base, "rsb", "on", rows, self.cfg)
                self.assertIsNone(trial["command_tracking_kl_auc"])
                self.assertIsNone(trial["hold_max_kl"])
                self.assertIsNone(trial["joint_success"])
                self.assertTrue(trial["acquisition_event"])
                self.assertEqual(trial["observed_blocks"], 7)
                self.assertFalse(trial["valid"])
                self.assertEqual(trial["execution_status"], "complete")
                self.assertIsNone(trial["failure_id"])

    def test_regime_loss_with_no_kl_remains_an_outcome(self):
        self.rows[5].update(symmetric_kl=None, valid=False,
                            observation_status="regime_lost")
        trial = campaign.hold_trial(self.base, "fisher", "on", self.rows, self.cfg)
        self.assertFalse(trial["joint_success"])
        self.assertTrue(trial["acquisition_event"])
        self.assertIsNone(trial["command_tracking_kl_auc"])
        self.assertEqual(trial["execution_status"], "complete")

    def test_missing_acquisition_kl_does_not_erase_resolved_hold(self):
        self.rows[0].update(symmetric_kl=None, valid=False,
                            observation_status="unresolved")
        trial = campaign.hold_trial(self.base, "rsb", "on", self.rows, self.cfg)
        self.assertIsNone(trial["command_tracking_kl_auc"])
        self.assertAlmostEqual(trial["hold_max_kl"], .007)
        self.assertTrue(trial["joint_success"])

    def test_incomplete_and_numerically_failed_paths_keep_null_auc(self):
        for rows in ([], self.rows[:5]):
            with self.subTest(observed_blocks=len(rows)):
                trial = campaign.hold_trial(self.base, "rsb", "on", rows, self.cfg,
                                             failure_id="numerical_0001")
                self.assertIsNone(trial["command_tracking_kl_auc"])
                self.assertIsNone(trial["hold_max_kl"])
                self.assertIsNone(trial["joint_success"])
                self.assertEqual(trial["observed_blocks"], len(rows))
                self.assertEqual(trial["execution_status"], "numerical_failure")
                self.assertEqual(trial["failure_id"], "numerical_0001")

    def test_both_command_modes_finish_after_a_boundary_observation(self):
        # Mock the plant, not the path orchestration or endpoint calculations.
        def state():
            return dict(seed=123, actuator=SimpleNamespace(
                eta_g=.003, n_hits=0, n_values=1, reset_diagnostics=lambda: None))

        observations = []
        for _ in range(2):
            for block in range(1, 8):
                row = dict(beta_hat=.5, valid=True)
                if block == 6:
                    row.update(beta_hat=0.0, valid=False, numerical_failure="beta_unresolved")
                observations.append((row, {}))
        model = dict(usable=True, times=[], gains=[], drifts=[])
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(shared, "clone_state", side_effect=lambda *args: state()), \
                patch.object(shared, "train") as train, \
                patch.object(shared, "score", return_value=(np.array([.89, .8]), np.zeros((2, 1, 2)))), \
                patch.object(campaign, "observe", side_effect=observations), \
                patch.object(campaign, "command_target", return_value=.5), \
                patch.object(campaign, "predict_outward", return_value=[]):
            trials, timeline = campaign.hold_commands(
                state(), self.base, "rsb", model, self.cfg, object(), Path(temp))
            self.assertEqual(train.call_count, 14)
            self.assertEqual(len(timeline), 14)
            self.assertEqual([r["controller_mode"] for r in trials], ["off", "on"])
            self.assertEqual(len(list(Path(temp).glob("*_tasks.npz"))), 2)
            for trial in trials:
                self.assertIsNone(trial["command_tracking_kl_auc"])
                self.assertFalse(trial["joint_success"])
                self.assertTrue(trial["acquisition_event"])
                self.assertEqual(trial["observed_blocks"], 7)
                self.assertEqual(trial["execution_status"], "complete")


class HoldingExecutionTests(unittest.TestCase):
    @staticmethod
    def nominated(candidates,cfg):
        return dict(fisher=candidates[3],rsb=candidates[0],candidates=candidates,selection_certified=False)

    def test_two_budgets_share_off_and_partial_failure_keeps_observed_prefix(self):
        original_freeze=campaign.freeze_predictions
        def frozen_fixture(bases,responses,cfg):
            # A truth-known forecast fixture exercises secondary execution;
            # these synthetic nominations are not scientific evidence.
            frozen=original_freeze(bases,responses,cfg)
            for s,beta,gain in (("rsb",.5,-1.),("fisher",.1,-.3)):
                point=frozen["selection"][s]
                point["beta"]=beta
                model=frozen["models"][str(point["control_index"])]
                model.update(usable=True,gains=[gain]*4,drifts=[0.]*4)
            frozen["command_budgets"]=h.budget_schedule(frozen,cfg)
            self.assertIsNotNone(frozen["command_budgets"]["secondary"])
            return frozen
        cfg=campaign.resolved_config(config())
        failed_seed=h.campaign_seeds(cfg,"validation")[0]
        original_train=shared.train
        def fail(state,n,c,budget):
            context=state.get("training_context",{})
            if n and state["seed"] == failed_seed and context.get("strategy") == "rsb" and context.get("controller_mode") == "on" and context.get("block") == 6:
                hook=state["model"].readout.weight.register_hook(lambda g: shared._torch().full_like(g,float("nan")))
                try: return original_train(state,n,c,budget)
                finally: hook.remove()
            return original_train(state,n,c,budget)
        with tempfile.TemporaryDirectory() as temp, patch.object(campaign,"select_strategies",side_effect=self.nominated), \
                patch.object(campaign,"freeze_predictions",side_effect=frozen_fixture), \
                patch.object(shared,"train",side_effect=fail):
            p=Path(temp)
            result=campaign.run(config(),p)
            self.assertEqual(result["n_numerical_failures"],1)
            self.assertEqual(result["n_trials"],18)
            self.assertLessEqual(result["reserved_optimizer_updates"],cfg["budget"]["maximum_optimizer_updates"])
            summary=analysis.analyze(p)
            self.assertEqual(summary["primary"]["n_planned"],3)
            from rstlib.analysis.plot_rnn_response import rows
            trials=rows(p/"trials.csv")
            self.assertFalse(any(r["command_budget"] == "secondary" and r["controller_mode"] == "off" for r in trials))
            trial=next(r for r in trials if r["seed"] == failed_seed and r["strategy"] == "rsb" and r["controller_mode"] == "on" and r["command_budget"] == "primary")
            self.assertEqual(trial["observed_blocks"],5)
            self.assertIsNotNone(trial["failure_id"])
            self.assertEqual(result["n_timeline_rows"],7*18-9)
            self.assertEqual(len(summary["success_rates"]["secondary"]),4)
            first=next((p/"commands").rglob("seed*_block1.npz"))
            first.unlink()
            with self.assertRaisesRegex(ValueError,"spectra"): analysis.analyze(p)

    def test_real_commands_and_artifact_reanalysis(self):
        def selected(candidates,cfg):
            return dict(fisher=candidates[3],rsb=candidates[0],candidates=candidates,selection_certified=False)
        with tempfile.TemporaryDirectory() as temp, patch.object(campaign,"select_strategies",side_effect=selected):
            p=Path(temp)
            result=campaign.run(config(),p)
            self.assertTrue(result["artifact_contract"]["archive_consistent"])
            summary=analysis.analyze(p)
            self.assertEqual(summary["primary"]["n_planned"],3)
            frozen=(p/"frozen_predictions.json").read_bytes()
            self.assertEqual(summary["population_audit"]["status"], "verified")
            from rstlib.analysis.plot_rnn_response import rows
            from rstlib.core.rnn_command import fitted_law, law_samples
            cfg = campaign.resolved_config(config())
            for row in rows(p/"timeline.csv"):
                path=p/"commands"/row["command_budget"]/f"seed{int(row['seed'])}_{row['strategy']}_{row['controller_mode']}_block{int(row['block'])}.npz"
                with np.load(path) as raw:
                    self.assertTrue(raw["mask_population"].all())
                    beta=fitted_law(law_samples(raw["tau_all"],cfg),cfg)["beta_hat"]
                self.assertAlmostEqual(row["beta_hat"],beta)
            original_predict=analysis.predict_outward
            def rounded_prediction(*args,**kwargs):
                trace=original_predict(*args,**kwargs)
                for row in trace:
                    row["symmetric_kl"]=float(np.nextafter(row["symmetric_kl"],np.inf))
                return trace
            with patch.object(analysis,"predict_outward",side_effect=rounded_prediction):
                self.assertEqual(analysis.analyze(p),summary)
            paths=analysis.plot(p,p,dpi=40)
            self.assertTrue(all(path.exists() for path in paths))
            self.assertEqual(frozen,(p/"frozen_predictions.json").read_bytes())
            from PIL import Image
            with Image.open(p/"exp2_rnn_responses.png") as image:
                self.assertGreaterEqual(image.info["dpi"][0],399)
            # Endpoint reanalysis is anchored to the timeline, not trial labels.
            path=p/"frozen_predictions.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError,"frozen predictions"): analysis.analyze(p)

    def test_plain_launcher_current_contract_and_auto_analysis(self):
        c=config()["rnn_arm"]
        keys=("device","hidden_size","minimum_active_units","minimum_tail_units","batch_size",
              "train_steps","frozen_settle_steps","readout_batches","evaluation_batches",
              "task_time_constant","reach_task_time_constant","task_burnin_times","scored_input_steps",
              "settle_steps","measurement_steps","probe_batch_size","probe_scored_steps","rayleigh_samples",
              "response_times","command_block_steps","blocks_per_phase","command_hold_blocks",
              "prediction_margin_blocks","network_seed_stride","reach_lags","reach_train_samples",
              "reach_test_samples","response_evaluation_seeds","bootstrap","task_diagnostics")
        specs=[]
        for key in keys:
            v=c[key]
            value=",".join(map(str,v)) if isinstance(v,list) else str(v).lower() if isinstance(v,bool) else str(v)
            specs.append(f"rnn_arm.{key}={value}")
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            env={k:v for k,v in os.environ.items() if not k.startswith(("X_","RST_"))}
            env.update(PYTHON=sys.executable,RESULTS_DIR=temp,X_RNN_SET=" ".join(specs),MPLCONFIGDIR=str(Path(temp)/"mpl"))
            proc=subprocess.run(["bash",str(root/"rst.sh"),"exp1","smoke"],cwd=root,env=env,
                                capture_output=True,text=True,timeout=120)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
            p=Path(temp)/"exp2_acquisition_maintenance_smoke/rnn"
            result=json.loads((p/"analysis_summary.json").read_text())
            self.assertEqual(result["contract"],h.HOLD_CONTRACT)
            self.assertEqual(result["simulation_status"],"complete")
            self.assertEqual(result["population_audit"]["population_estimand"],"all_neurons")
            self.assertEqual(result["population_audit"]["status"],"verified")
            self.assertTrue((Path(temp)/"rst_exp2_acquisition_maintenance_smoke.log").exists())
            self.assertTrue((Path(temp)/"plot_exp2_acquisition_maintenance_smoke.log").exists())


if __name__ == "__main__": unittest.main()
