"""Follow-up reports preserve absolute qualification and negative-endpoint scope."""
from copy import deepcopy
import unittest

from rstlib.analysis.navigation_followup import _negative_review, _selection_preview
from rstlib.core import rnn_navigation as nav


def record(key, seed, stability, mean, interval):
    return dict(candidate_id=key, seed=seed, beta=.4, information=1/stability,
        information_source="fitted_truncated_pareto_scalar", task_score=.99,
        origin_task_score=.99, central_task_score=.99, stationary=True,
        origin_stationary=True, response_stationary=True, support_valid=True,
        optimizer_state_complete=True, numerical_resolved=True,
        origin_numerical_resolved=True, gain_kappa=.1, gain_eta=-.2,
        horizon=dict(status="interval", lower=10., upper=20.),
        reach_prefix=dict(threshold=.5, scores=[dict(tau=10., mean=mean,
            simultaneous_interval=list(interval), standard_error=.01)]))


class FollowupAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.seeds = list(range(10))
        self.candidates = [dict(candidate_id=key, kappa_act=1., eta_G=.01, interior=False)
                           for key in ("a", "b")]
        self.cfg = nav.navigation_config(bootstrap_replicates=300)

    def test_chart_blocker_is_not_automatically_the_primary_negative_candidate(self):
        rows = [r for seed in self.seeds for r in
                [record("a", seed, .2, .9, [.8, 1.]),
                 record("b", seed, .6, .45, [.1, .8])]]
        original = deepcopy(rows)
        result = _negative_review(rows, self.candidates, self.seeds, self.cfg,
                                  dict(minimum_horizon=10., minimum_stability=.4))
        self.assertIsNone(result["candidate_states"]["b"])
        self.assertFalse(result["known_exclusion_at_every_qualified_candidate"])
        self.assertEqual(result["nearest_candidate_if_exclusion_certified"], "a")
        self.assertTrue(all(r["attained"] is False for r in result["nearest_candidate_development_outcomes"]))
        self.assertEqual(rows, original)

    def test_favorable_mean_cannot_replace_absolute_lower_bound_qualification(self):
        rows = [r for seed in self.seeds for r in
                [record("a", seed, .3, .7, [.65, .75]),
                 record("b", seed, .3, .8, [.48, 1.12])]]
        development = nav.summarize_development(rows, self.candidates, self.seeds, self.cfg)
        result = _selection_preview(development, rows, self.seeds,
            dict(minimum_horizon=10., minimum_stability=.2), self.cfg)
        self.assertEqual(result["eligible_candidate_ids"], ["a"])
        self.assertIsNone(result["candidate_states"]["b"])
        self.assertEqual(result["fiber"]["member_candidate_ids"], ["a"])


if __name__ == "__main__":
    unittest.main()
