import unittest

from rstlib.analysis.navigation_reach_validation import _census, _front_comparisons, _join


def control(cid, x, z, upper=None):
    return dict(control_id=cid, median_log_stability=x, median_log_reach=z,
                median_log_reach_point_lower=z, median_log_reach_point_upper=z if upper is None else upper)


class UniformFrontTests(unittest.TestCase):
    def test_unavailable_parent_origin_keeps_its_seed_in_the_grid(self):
        seeds = list(range(24))
        original = [dict(candidate_id="c", seed=i, kappa_act=0.005, eta_G=0.003,
                         numerical_resolved=False) for i in seeds]
        supplement = [dict(row, status="unavailable_parent_origin", optimizer_updates=0,
                           origin_model_sha256=None) for row in original]
        _, _, points = _join(supplement, original, seeds, ["c"])
        self.assertEqual([row["seed"] for row in points], seeds)
        self.assertTrue(all(row["original_status"] == row["status"] == "unavailable" for row in points))
        self.assertTrue(all(row["log_stability"] is None and row["log_reach_upper"] == "inf" for row in points))
        prior, _, published_points = _join(supplement, original, seeds, ["c"], compare_original=False)
        self.assertEqual(prior, [])
        self.assertTrue(all("original_status" not in row for row in published_points))
        census = _census(published_points, "c", compare_original=False)
        self.assertEqual(census["unavailable"], 24)
        self.assertNotIn("transitions", census)

    def test_adjacent_pairs_follow_only_eligible_nondominated_controls(self):
        controls = [control("dominated", 2, 1), control("off_band", 4, 4),
                    control("right", 3, 1), control("left", 1, 3), control("middle", 2, 2)]
        gate = {"rows": [dict(candidate_id=c["control_id"], qualified=c["control_id"] != "off_band")
                         for c in controls]}
        vertices, edges = _front_comparisons(controls, gate)
        self.assertEqual(vertices, ["right", "middle", "left"])
        self.assertEqual([(row["first_control"], row["second_control"]) for row in edges],
                         [("right", "middle"), ("middle", "left")])

    def test_open_competitor_can_prevent_a_vertex_from_being_identified(self):
        controls = [control("right", 3, 1), control("open", 2, None, "inf"), control("left", 1, 3)]
        controls[1]["median_log_reach_point_lower"] = 1.5
        gate = {"rows": [dict(candidate_id=c["control_id"], qualified=True) for c in controls]}
        self.assertEqual(_front_comparisons(controls, gate), (["right"], []))
