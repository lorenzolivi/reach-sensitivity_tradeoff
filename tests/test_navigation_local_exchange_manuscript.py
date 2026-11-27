"""Bounds used to display the empirical summary boundary are not discarded."""
from diagnostics.navigation_local_exchange_manuscript import _resolved_boundary


def point(name, x, y=None, low=None, high=None):
    return dict(control_id=name, median_log_stability=x, median_log_reach=y,
                median_log_reach_point_lower=y if low is None else low,
                median_log_reach_point_upper=y if high is None else high)


def ids(rows):
    return [r["control_id"] for r in _resolved_boundary(rows)]


def test_dominated_summary_is_not_connected():
    rows = [point("narrow", 3., 1.), point("middle", 2., 2.),
            point("dominated", 1.5, 1.5), point("broad", 1., 3.)]
    assert ids(rows) == ["narrow", "middle", "broad"]


def test_open_higher_stability_candidate_can_hide_boundary():
    rows = [point("resolved", 1., 3.), point("open", 2., low=2., high="inf")]
    assert ids(rows) == []


def test_open_lower_stability_candidate_does_not_hide_narrow_boundary():
    rows = [point("resolved", 2., 2.), point("open", 1., low=3., high="inf")]
    assert ids(rows) == ["resolved"]


def test_equal_points_do_not_strictly_dominate_each_other():
    assert ids([point("a", 2., 2.), point("b", 2., 2.)]) == ["a", "b"]
