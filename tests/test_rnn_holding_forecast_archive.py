"""Artifact-only forecast checks; no network construction or training imports."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from rstlib.analysis.rnn_holding import archived_command_forecast
from rstlib.core.rnn_holding import joint_endpoint
from rstlib.core.rnn_response import command_target, predict_outward


class ArchivedHoldingForecastTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)/"target_rsb_123.json"
        self.cfg = dict(
            beta_resolution_floor=.02, beta_fit_upper=2., command_beta_max=.95,
            command_kl=.05, tau_min=10., tau_max=120000., epsilon_kl=.01,
            max_log_step=.16, energy_budget=.7168, feedback_gain=1.,
            eta_min=.00001, eta_max=1., blocks_per_phase=4,
            command_block_steps=1, command_hold_blocks=2,
            task_min_score=.5, task_retention_margin=.05,
        )
        self.base = dict(beta_hat=.5, task_score=.9, valid=True)
        self.eta = .003
        self.model = dict(usable=True, times=[1, 4], gains=[-1., -1.], drifts=[0., 0.])
        target = command_target(self.base["beta_hat"], self.cfg)
        trace = predict_outward(self.base["beta_hat"], target, self.eta,
                                self.model["times"], self.model["gains"],
                                self.model["drifts"], self.cfg)
        self.archive = dict(target_beta=target, frozen_before_branches=True,
                            predictions=dict(on=trace))
        self.write_archive(self.archive)

    def write_archive(self, value):
        self.path.write_text(json.dumps(value))

    def replay(self, *, observed=False):
        return archived_command_forecast(self.path, self.base, self.eta, self.model,
                                         self.cfg, "on", has_observations=observed)

    def test_unstarted_branch_retains_frozen_acquisition_forecast(self):
        target, forecast = self.replay()
        self.assertEqual(target, self.archive["target_beta"])
        self.assertTrue(forecast["event"])
        self.assertEqual(forecast["time_blocks"], 2)
        self.assertEqual(self.replay(observed=True), (target, forecast))
        # Keeping a prediction cannot manufacture an observed acquisition.
        self.assertIsNone(joint_endpoint([], self.base, self.cfg)["acquisition_event"])

    def test_absent_archive_is_unavailable_only_for_unstarted_path(self):
        self.path.unlink()
        self.assertEqual(self.replay(),
                         (None, dict(event=None, time_blocks=None, status="unavailable")))
        with self.assertRaisesRegex(ValueError, "lacks its frozen forecast"):
            self.replay(observed=True)

    def test_unstarted_path_still_requires_frozen_origin_target(self):
        for change in (dict(frozen_before_branches=False),
                       dict(target_beta=self.archive["target_beta"]+.01)):
            with self.subTest(change=change):
                self.write_archive(dict(self.archive, **change))
                with self.assertRaisesRegex(ValueError, "not frozen from its own origin"):
                    self.replay()

    def test_unstarted_path_still_replays_full_controller_forecast(self):
        archive = copy.deepcopy(self.archive)
        archive["predictions"]["on"][0]["action"] += .001
        self.write_archive(archive)
        with self.assertRaisesRegex(ValueError, "differs from its frozen response model"):
            self.replay()


if __name__ == "__main__":
    unittest.main()
