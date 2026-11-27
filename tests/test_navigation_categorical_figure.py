"""Saved categorical evidence stays separate from the continuous fiber test."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.analysis.navigation_pareto import fiber_table, fiber_validation_figure


def example(categorical=True):
    frozen=dict(selections=[],config=dict(fiber_beta_equivalence_margin=.02,
        fiber_reach_loss_margin=.01,fiber_stability_relative_loss_margin=.02))
    row=dict(requirement_id="near",selected_candidate_id="anchor",comparator_candidate_id="added",
        anchor_candidate_id="anchor",prespecified_secondary=True,paired_secondary_supported=False,
        beta_difference=dict(mean_difference=.001,confidence_interval=[-.004,.007]),
        reach_difference=dict(mean_difference=-.021,confidence_interval=[-.029,-.011]),
        stability_relative_difference=dict(mean_difference=-.003,confidence_interval=[-.018,.01]),
        gain_difference=dict(mean_difference=.075,confidence_interval=[.03,.117]))
    if categorical:
        row["categorical_secondary"]=dict(requested_prefix=10000,
            both_prefix_attainment=dict(n_planned=24,attained=20,not_attained=2,unresolved=2,
                empirical_probability_bounds=[20/24,22/24],confidence_interval=[.63,.99]),
            matched_beta_stability_and_response=True,continuous_secondary_supported=False,
            automatic_joint_verdict=None)
    return frozen,dict(fiber_validation=dict(comparisons=[row]))


class CategoricalFiberFigureTests(unittest.TestCase):
    def test_table_keeps_strict_result_and_flattens_all_planned_counts(self):
        frozen,evaluation=example()
        original=copy.deepcopy(evaluation)
        row=fiber_table(frozen,evaluation)[0]
        self.assertEqual(row["both_prefix_n_planned"],24)
        self.assertEqual(row["both_prefix_attained"],20)
        self.assertEqual(row["both_prefix_not_attained"],2)
        self.assertEqual(row["both_prefix_unresolved"],2)
        self.assertEqual(row["both_prefix_probability_lower"],20/24)
        self.assertTrue(row["categorical_matched_beta_stability_and_response"])
        self.assertFalse(row["paired_secondary_supported"])
        self.assertIsNone(row["categorical_secondary"]["automatic_joint_verdict"])
        self.assertEqual(evaluation,original)
        historical=fiber_table(*example(False))[0]
        self.assertNotIn("both_prefix_n_planned",historical)

    def test_optional_panel_unknowns_and_historical_continuous_panels(self):
        import matplotlib.pyplot as plt
        captures=[]
        with tempfile.TemporaryDirectory() as tmp:
            for categorical in (False,True):
                frozen,evaluation=example(categorical)
                path=Path(tmp)/f"fiber_{categorical}.png"
                with patch.object(plt,"close") as close:
                    self.assertEqual(fiber_validation_figure(frozen,evaluation,path,400),path)
                    fig=close.call_args.args[0]
                self.assertTrue(path.is_file())
                self.assertEqual(len(fig.axes),5 if categorical else 4)
                captures.append([[np.asarray(line.get_xdata()).tolist() for line in ax.lines] for ax in fig.axes[:4]])
                if categorical:
                    ax=fig.axes[4]
                    self.assertEqual(ax.get_xlabel(),"Both attain requested prefix")
                    self.assertTrue(any("20/24 attain; 2 do not; 2 unknown" in t.get_text() for t in ax.texts))
                    # Only confidence and unknown-range segments: no new success threshold.
                    self.assertEqual(len(ax.lines),2)
                    np.testing.assert_allclose(ax.lines[1].get_xdata(),[20/24,22/24])
                    self.assertTrue(any("continuous-score test is retained" in t.get_text() for t in fig.texts))
                plt.close(fig)
        self.assertEqual(captures[0],captures[1])


if __name__=="__main__":
    unittest.main()
