"""The sampling matrix must preserve context-only controls and the close fiber setting."""
from copy import deepcopy

import numpy as np
import pytest

from rstlib.analysis import navigation_reach_validation_figures as figures


def sample_report():
    # One context-only and one remeasured control at neighboring diffusion settings.
    return {
        "controls": [dict(control_id="subset", kappa=.0025, eta=.005196152423)],
        "sampled_controls": [
            dict(control_id="subset", kappa=.0025, eta=.005196152423, remeasured=True),
            dict(control_id="fiber", kappa=.0025, eta=.0049, remeasured=False),
            dict(control_id="other", kappa=.005, eta=.0049, remeasured=False),
        ],
    }


def test_grid_shows_each_distinct_setting_without_an_objective_estimate():
    report = sample_report()
    sampled = figures._sampled_grid(report)
    fig, ax = figures.plotting.plt.subplots()
    try:
        handles = figures._plot_grid(ax, sampled, {"subset": "A"})
        context, measured = [np.asarray(c.get_offsets()) for c in ax.collections]
        assert context.tolist() == [[0, 0], [1, 0]]
        assert measured.tolist() == [[0, 1]]
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["0.0049", "0.0052"]
        assert [h.get_label() for h in handles] == ["Control A (1)", "Other sampled controls (2)"]
        assert [t.get_text() for t in ax.texts] == ["A"]
    finally:
        figures.plotting.plt.close(fig)


def test_grid_requires_consistent_measurement_coverage_and_coordinates():
    report = sample_report()
    bad_flag = deepcopy(report)
    bad_flag["sampled_controls"][1]["remeasured"] = True
    moved = deepcopy(report)
    moved["sampled_controls"][0]["kappa"] *= .9
    duplicate = deepcopy(report)
    duplicate["sampled_controls"].append(duplicate["sampled_controls"][0])
    for invalid in (bad_flag, moved, duplicate):
        with pytest.raises(ValueError):
            figures._sampled_grid(invalid)
