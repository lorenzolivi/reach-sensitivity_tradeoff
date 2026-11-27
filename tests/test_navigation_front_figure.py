"""The main front figure preserves coverage, coordinates and open bounds."""
import copy
import csv
import json
import math

import pytest

from rstlib.analysis.navigation_front_figure import (
    _display_coordinate, _network_points, _registered_path_segments, _resolved_boundary, prepare_display, render,
)


def control(name, stability=.2, reach=5., *, front=False):
    return dict(control_id=name, on_registered_front=front,
        median_log_stability=math.log(stability), median_log_reach=math.log(reach),
        median_log_reach_point_lower=math.log(reach), median_log_reach_point_upper=math.log(reach),
        median_log_stability_lower=math.log(stability*.9), median_log_stability_upper=math.log(stability*1.1),
        median_log_reach_lower=math.log(reach*.9), median_log_reach_upper=math.log(reach*1.1))


def edge(a, b, *, front=True, lower=-.4, upper=-.2):
    return dict(first_control=a, second_control=b, front_pair=front, path_axis="diffusion",
        nested_median_exchange_lower=lower, nested_median_exchange_upper=upper,
        median_per_seed_exchange=-.3, median_model_reference=-.7)


def paired_observations(a="a", b="b"):
    row = dict(first_control=a, second_control=b, seed=41)
    for side in ("first", "second"):
        row.update({side+"_present": True, side+"_horizon_status": "interval",
            side+"_stability": .2, side+"_log_reach": math.log(5.),
            side+"_log_reach_lower": math.log(5.), side+"_log_reach_upper": math.log(5.)})
    return row


def test_axes_use_stability_and_log_horizon_without_reinterpreting_archived_medians():
    row = control("a", .2, 5.)
    x, r, low, high = _display_coordinate(row)
    assert x == pytest.approx(.2)
    assert r == pytest.approx(5.)
    assert low == pytest.approx(r) and high == pytest.approx(r)
    row.update(median_log_reach=None, median_log_reach_point_upper="inf")
    x, r, low, high = _display_coordinate(row)
    assert math.isnan(r) and high == math.inf
    assert low == pytest.approx(5.)


def test_front_edge_selection_is_independent_of_observed_sign_and_resolution():
    controls = [control(name, front=True) for name in ("a", "b", "c", "d")]
    controls.append(control("interior"))
    contrasts = [edge("a", "b", lower=.1, upper=.3),
        edge("b", "c", lower="-inf", upper="inf"),
        edge("c", "d", lower=None, upper=None),
        edge("a", "interior", front=False, lower=-.9, upper=-.8)]
    display = prepare_display(controls, contrasts)
    assert display["front_edges"] == contrasts[:3]
    assert display["controls"] == controls
    assert display["labels"] == {"a": "P1", "b": "P2", "c": "P3", "d": "P4"}


def test_all_operating_controls_remain_even_when_not_on_front():
    controls = [control(f"c{i:02}", .1+.01*i, 8.-.1*i, front=i<3) for i in range(22)]
    display = prepare_display(controls, [edge("c00", "c01"), edge("c01", "c02")])
    assert len(display["controls"]) == 22
    assert [r["control_id"] for r in display["controls"]] == [r["control_id"] for r in controls]
    assert len(display["front_edges"]) == 2


def test_registered_path_keeps_declared_neighbors_even_when_not_on_empirical_boundary():
    controls = [control(name, .4-.05*i, 5.+i, front=True) for i, name in enumerate(("a", "b", "c"))]
    controls.append(control("dominator", .35, 8.))
    display = prepare_display(controls, [edge("a", "b"), edge("b", "c"), edge("a", "dominator", front=False)])
    assert "c" not in [r["control_id"] for r in display["boundary"]]
    assert [[r["control_id"] for r in pair] for pair in
            _registered_path_segments(display["controls"], display["front_edges"])] == [["a", "b"], ["b", "c"]]


@pytest.mark.parametrize("coordinate", ["reach", "stability"])
def test_registered_path_never_bridges_or_imputes_an_interval_middle_control(coordinate):
    controls = [control(name, front=True) for name in ("a", "b", "c")]
    middle = controls[1]
    middle["median_log_"+coordinate] = None
    middle["median_log_"+coordinate+"_point_lower"] = math.log(.1 if coordinate == "stability" else 5.)
    middle["median_log_"+coordinate+"_point_upper"] = math.log(.3) if coordinate == "stability" else "inf"
    display = prepare_display(controls, [edge("a", "b"), edge("b", "c")])
    assert _registered_path_segments(display["controls"], display["front_edges"]) == []
    assert middle["median_log_"+coordinate] is None


def test_unknown_competitor_prevents_claiming_an_identified_boundary():
    unknown = control("unknown")
    unknown.update(median_log_stability=None, median_log_reach=None,
        median_log_reach_point_lower="-inf", median_log_reach_point_upper="inf")
    assert _resolved_boundary([control("known"), unknown]) == []


def test_low_stability_interval_does_not_hide_resolved_high_stability_boundary():
    low = control("interval", .15, 7.)
    low.update(median_log_stability=None,
        median_log_stability_point_lower=math.log(.14),
        median_log_stability_point_upper=math.log(.16),
        median_log_reach=None, median_log_reach_point_upper="inf")
    high, middle = control("high", .4, 5.), control("middle", .3, 6.)
    assert [r["control_id"] for r in _resolved_boundary([low, high, middle])] == ["high", "middle"]
    assert low["median_log_stability"] is None  # Bounds were not imputed to points.


def test_overlapping_stability_interval_still_prevents_resolved_dominance():
    other = control("interval", .15, 7.)
    other.update(median_log_stability=None,
        median_log_stability_point_lower=math.log(.14),
        median_log_stability_point_upper=math.log(.31),
        median_log_reach=None, median_log_reach_point_upper="inf")
    assert _resolved_boundary([control("known", .3, 6.), other]) == []


def test_censored_control_can_dominate_a_registered_control_from_its_lower_bound():
    registered = control("registered", .237, 10.23, front=True)
    censored = control("fiber", .242, 10.31)
    censored.update(median_log_reach=None, median_log_reach_point_upper="inf")
    assert _resolved_boundary([registered, censored]) == []


def test_network_cloud_deduplicates_graph_edges_and_keeps_censored_observations():
    first = paired_observations("a", "b")
    second = paired_observations("b", "c")
    second.update(second_horizon_status="right_censored", second_log_reach=None,
        second_log_reach_upper="inf")
    points = _network_points([first, second, first])
    assert [(p["control_id"], p["seed"]) for p in points] == [("a", "41"), ("b", "41"), ("c", "41")]
    assert math.isnan(points[-1]["reach"]) and points[-1]["upper"] == math.inf
    assert points[-1]["lower"] == pytest.approx(5.)
    changed = copy.deepcopy(second)
    changed["first_stability"] = .3
    with pytest.raises(ValueError, match="inconsistent repeated"):
        _network_points([first, changed])


def _write_tables(directory, controls, contrasts, pairs=()):
    directory.mkdir()
    for name, rows in (("controls", controls), ("contrasts", contrasts), ("seed_pairs", pairs)):
        if not rows:
            continue
        with (directory/f"local_exchange_{name}.csv").open("w") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (directory/"local_exchange_metadata.json").write_text(json.dumps(dict(phase="validation", planned_seed_ids=[41])))


def test_render_keeps_unavailable_front_control_and_open_rate_in_provenance(tmp_path):
    controls = [control("a", .3, 4., front=True), control("b", .2, 5., front=True)]
    controls[1].update(median_log_stability=None, median_log_stability_lower="-inf",
        median_log_stability_upper="inf", median_log_reach=None,
        median_log_reach_point_lower="-inf", median_log_reach_point_upper="inf",
        median_log_reach_lower="-inf", median_log_reach_upper="inf")
    contrasts = [edge("a", "b", lower="-inf", upper="inf")]
    pair = paired_observations()
    pair.update(second_present=False, second_horizon_status="unavailable", second_stability=None,
        second_log_reach=None, second_log_reach_lower="-inf", second_log_reach_upper="inf")
    source = tmp_path/"source"
    _write_tables(source, controls, contrasts, [pair])
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    png, metadata = render(source, tmp_path/"output", dpi=400)
    assert png.name == "exp3_pareto_front.png" and png.is_file()
    exchange = png.with_name("exp3_relative_exchange.png")
    assert exchange.is_file()
    assert metadata["images"] == dict(front=str(png), exchange=str(exchange))
    assert metadata["displayed_control_ids"] == ["a", "b"]
    assert metadata["unavailable_coordinate_control_ids"] == ["b"]
    assert metadata["planned_network_observations"] == 2
    assert metadata["displayed_networks"] == 1
    assert metadata["front_edges"] == 1 and metadata["interval_counts"]["open"] == 1
    assert metadata["phase"] == "validation"
    assert json.loads((png.parent/"pareto_front_figure_sources.json").read_text()) == metadata
    assert before == {p.name: p.read_bytes() for p in source.iterdir()}
    from PIL import Image
    for path in (png, exchange):
        with Image.open(path) as image:
            assert image.info["dpi"][0] >= 399.9


def test_render_shows_interval_coordinates_without_inventing_median(tmp_path):
    known = control("known", .4, 5.)
    known.update(median_log_stability_point_lower=math.log(.4),
                 median_log_stability_point_upper=math.log(.4))
    bounded = control("bounded", .15, 7.)
    bounded.update(median_log_stability=None, median_log_reach=None,
        median_log_stability_point_lower=math.log(.14),
        median_log_stability_point_upper=math.log(.16),
        median_log_reach_point_upper="inf", median_log_reach_upper="inf")
    source = tmp_path/"source"
    _write_tables(source, [known, bounded], [edge("known", "bounded", front=False)])
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    _, metadata = render(source, tmp_path/"output", dpi=400)
    assert metadata["interval_coordinate_control_ids"] == ["bounded"]
    assert metadata["unavailable_coordinate_control_ids"] == []
    assert metadata["resolved_boundary_control_ids"] == ["known"]
    assert before == {p.name: p.read_bytes() for p in source.iterdir()}
