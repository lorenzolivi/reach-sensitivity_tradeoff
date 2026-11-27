"""No replay as replication, and no outcome-selected reach-test family."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


from rstlib.core.campaign_provenance import assert_fresh_campaign, replay_audit, REPLAY_TABLES
from rstlib.core.rnn_response import CONTRACT
from rstlib.analysis.plot_rnn_response import kernel_contrasts, passive_comparison


def config(seed=4000000):
    return dict(workflow_contract=CONTRACT, seed=seed, selection_seeds=4, evaluation_seeds=6,
                response_evaluation_seeds=6, confidence=.95, bootstrap=100,
                minimum_evaluation_seeds=3, minimum_evaluation_reliability_fraction=.9,
                epsilon_kl=.01, kernel_taus=[30., 100., 300., 1000., 3000., 10000.],
                control_values=[.003, .009, .027, .081], kernel_test_replicates=3,
                probe_max_mc_standard_error=.25, response_times=[200, 2400])


def archive(root, name, cfg):
    p = Path(root)/name/"rnn"
    p.mkdir(parents=True)
    (p/"resolved_config.json").write_text(json.dumps(cfg))
    return p


class CampaignProvenanceTests(unittest.TestCase):
    def test_relocated_electricity_smoke_and_full_reserve_seed_intervals(self):
        from rstlib.experiments.rnn_response_electricity import CONTRACT as smoke_contract
        from rstlib.experiments.rnn_response_electricity_full import CONTRACT as full_contract
        for contract in (smoke_contract, full_contract):
            with self.subTest(contract=contract), tempfile.TemporaryDirectory() as temp:
                old = dict(config(), workflow_contract=contract, dataset="electricity",
                           network_seed_stride=50000, train_steps=2048)
                archive(temp, "relocated_campaign", old)
                for delta in (0, 1, 2047):
                    proposed = dict(old, workflow_contract=full_contract, seed=old["seed"]+delta)
                    with self.assertRaisesRegex(ValueError, "reuses an archived"):
                        assert_fresh_campaign(proposed, [temp])
                assert_fresh_campaign(dict(old, seed=old["seed"]+10000000), [temp])

    def test_electricity_partial_metadata_reserves_seeds(self):
        with tempfile.TemporaryDirectory() as temp:
            old = dict(config(), workflow_contract="electricity_acquisition_hold_full_v1", dataset="electricity")
            (Path(temp)/"run_metadata.json").write_text(json.dumps({"config": old, "status": "running"}))
            with self.assertRaisesRegex(ValueError, "reuses an archived"):
                assert_fresh_campaign(old, [temp])

    def test_same_seed_is_allowed_across_datasets_but_not_within_one_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            synthetic = config()  # Legacy missing dataset means synthetic.
            archive(temp, "synthetic", synthetic)
            electricity = dict(config(), workflow_contract="electricity_acquisition_hold_full_v1", dataset="electricity")
            assert_fresh_campaign(electricity, [temp])
            with self.assertRaisesRegex(ValueError, "reuses an archived"):
                assert_fresh_campaign(dict(synthetic, dataset="synthetic"), [temp])
        with tempfile.TemporaryDirectory() as temp:
            archive(temp, "electricity", electricity)
            assert_fresh_campaign(synthetic, [temp])

    def test_replay_audit_keeps_datasets_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            old = archive(temp, "synthetic", config())
            current = archive(temp, "electricity", dict(config(), dataset="electricity",
                              workflow_contract="electricity_acquisition_hold_full_v1"))
            for directory in (old, current):
                for name in REPLAY_TABLES:
                    (directory/name).write_text("seed,value\n1,2\n")
            self.assertFalse(replay_audit(current)["exact_command_response_replay"])
            self.assertEqual(replay_audit(current)["matches"], [])

    def test_root_and_partial_overlap_refused_but_fresh_root_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            archive(temp, "renamed_run", config())
            for root in (4000000, 4000001, 4699999):
                with self.assertRaisesRegex(ValueError, "reuses an archived"):
                    assert_fresh_campaign(config(root), [temp])
            assert_fresh_campaign(config(20260918), [temp])

    def test_running_metadata_also_reserves_seeds(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp)/"run_metadata.json").write_text(json.dumps({"config": config(), "status": "running"}))
            with self.assertRaises(ValueError):
                assert_fresh_campaign(config(), [temp])

    def test_replay_requires_all_four_tables_and_missing_is_not_equal(self):
        with tempfile.TemporaryDirectory() as temp:
            old, new = [archive(temp, name, config()) for name in ("dev1", "full")]
            for name in REPLAY_TABLES:
                for directory in (old, new):
                    (directory/name).write_text("seed,value\n1,2\n")
            before = (old/"resolved_config.json").read_bytes()
            self.assertTrue(replay_audit(new)["exact_command_response_replay"])
            (old/"validation_responses.csv").unlink()
            audit = replay_audit(new)
            self.assertFalse(audit["exact_command_response_replay"])
            self.assertIsNone(audit["matches"][0]["tables"]["validation_responses.csv"])
            self.assertEqual(before, (old/"resolved_config.json").read_bytes())

    def test_dispatch_refuses_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temp:
            archive(temp, "old", config())
            root = Path(__file__).resolve().parents[1]
            run = subprocess.run([sys.executable, str(root/"run.py"), "--experiment", "exp1",
                                  "--modality", "rnn", "--profile", "full", "--rnn-arm",
                                  "--output-root", temp, "--set", "rnn_arm.seed=4000000"],
                                 cwd=root, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("reuses an archived", run.stderr)
            self.assertFalse((Path(temp)/"exp2_acquisition_maintenance_full").exists())


class CampaignReportingTests(unittest.TestCase):
    def test_holm_keeps_saturated_cells_until_prospectively_declared(self):
        cfg = config()
        rows = [dict(phase="validation", control_index=i, seed=cfg["seed"]+1000000+s, tau=t,
                     score=.99+i*.001)
                for i in (0, 3) for s in range(6) for t in cfg["kernel_taus"]]
        old = kernel_contrasts(rows, cfg)
        self.assertEqual(len(old["family"]), 6)
        self.assertTrue(all(r["holm_sign_p"]==.1875 for r in old["cells"]))
        cfg["reach_primary_taus"] = [1000., 3000.]
        new = kernel_contrasts(rows, cfg)
        self.assertEqual([r["holm_sign_p"] for r in new["cells"]], [None, None, None, .0625, .0625, None])


    def test_passive_floor_and_asymmetry_remain_separate(self):
        cfg = config()
        row = dict(control_index=0, seed=1, elapsed_updates=2400, valid=True,
                   measured_motion=.008, predicted_motion=.002, signed_asymmetry=-.01)
        floor = dict(control_index=0, seed=1, elapsed_updates=2400, valid=True, divergence_floor=.001)
        result = passive_comparison([row], [floor], cfg)[-1]
        self.assertEqual(row["measured_motion"], .008)
        self.assertEqual(row["motion_to_sham_ratio"], 8)
        self.assertEqual(result["quantities"]["signed_asymmetry"]["estimate"], -.01)
        self.assertEqual(result["ratio_of_means"]["predicted_motion"], 4)
        passive_comparison([row], [], cfg)
        self.assertIsNone(row["sham_floor"])

    def test_next_profile_is_fresh_with_frozen_reach_cells_and_budget(self):
        from rstlib.profiles import load_profile
        from rstlib.experiments.rnn_response import resolved_config
        cfg = resolved_config(load_profile("full"))
        self.assertEqual(cfg["seed"], 602610050)
        self.assertEqual(cfg["evaluation_seeds"], 24)
        self.assertEqual(cfg["reach_primary_taus"], [1000., 3000.])
        self.assertEqual(cfg["kernel_history_steps"], 300300)
        self.assertEqual(cfg["budget"]["maximum_optimizer_updates"], 1783168)
