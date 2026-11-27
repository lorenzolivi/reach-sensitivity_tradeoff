import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from diagnostics.navigation_information_check import analyze, plot, report_lines
from rstlib.core.measurement import truncated_pareto_fisher


def fixture(*, extra_exponent=.4, seeds=(10, 20, 30, 40)):
    rows = []
    for k, kappa in enumerate((.00125, .0025, .005)):
        controls = [(f"k{k:03d}_e{j:03d}", .003*3**(j/2)) for j in range(7)]
        if k == 1:
            controls.append(("fiber", .0049))
        for cid, eta in controls:
            for s, seed in enumerate(seeds):
                beta = .45*(eta/.003)**(-.45)*(1+.015*s)*(.8+.2*k)
                information = truncated_pareto_fisher(beta, 10., 120000.)
                variance = information*beta**(-extra_exponent)*math.exp(.03*s)
                rows.append(dict(experiment="navigation", kind="frozen", control_id=cid,
                    kappa=kappa, eta=eta, seed=seed, resolved=True, beta=beta,
                    information=information, variance=variance, ratio=variance/information,
                    ks=.1, local_gamma_c=.3, flagged=cid == "k002_e000"))
    return rows


class NavigationInformationTests(unittest.TestCase):
    def test_all_controls_and_adjacent_paths_compare_exact_finite_window_secants(self):
        rows = fixture()
        original = copy.deepcopy(rows)
        rows += [{**rows[0], "kind": "training_window"}, {**rows[0], "experiment": "decoupling"}]
        result = analyze(rows, replicates=80, seed=2)
        self.assertEqual((len(result["controls"]), len(result["adjacent_contrasts"])), (22, 19))
        self.assertEqual(len(result["paired_components"]), 19*4)
        for kappa, number in ((.00125, 6), (.0025, 7), (.005, 6)):
            self.assertEqual(sum(r["kappa"] == kappa for r in result["adjacent_contrasts"]), number)
        pairs = {(r["first_control"], r["second_control"]) for r in result["adjacent_contrasts"]}
        self.assertIn(("k001_e000", "fiber"), pairs)
        self.assertIn(("fiber", "k001_e001"), pairs)
        for r in result["adjacent_contrasts"]:
            selected = [x for x in result["paired_components"] if x["first_control"] == r["first_control"]
                        and x["second_control"] == r["second_control"]]
            expected = -np.mean([x["delta_log_information"] for x in selected])/np.mean([x["delta_log_beta"] for x in selected])
            self.assertAlmostEqual(r["gamma_information_secant"], expected)
            self.assertNotAlmostEqual(expected, 2.)
            self.assertAlmostEqual(r["elasticity_difference"], .4)
            self.assertAlmostEqual(r["elasticity_difference_lower"], .4)
            self.assertAlmostEqual(r["elasticity_difference_upper"], .4)
            self.assertEqual(r["joint_finite_replicates"], 80)
            self.assertFalse(r["denominator_interval_contains_zero"])
        self.assertEqual(rows[:len(original)], original)
        json.dumps(result, allow_nan=False)

    def test_canonical_family_has_zero_residual_without_a_fixed_two_benchmark(self):
        result = analyze(fixture(extra_exponent=0.), replicates=60)
        for r in result["adjacent_contrasts"]:
            self.assertAlmostEqual(r["gamma_variance_secant"], r["gamma_information_secant"])
            self.assertAlmostEqual(r["elasticity_difference"], 0., places=12)
        self.assertLess(max(r["gamma_information_secant"] for r in result["adjacent_contrasts"]), 2.)

    def test_missing_and_unresolved_seeds_remain_planned_without_qualification_filter(self):
        rows = fixture()
        rows = [r for r in rows if not (r["control_id"] == "k002_e000" and r["seed"] == 10)]
        for r in rows:
            if r["control_id"] == "k002_e000" and r["seed"] == 20:
                r["resolved"] = False
        result = analyze(rows, replicates=40)
        control = next(r for r in result["controls"] if r["control_id"] == "k002_e000")
        self.assertEqual((control["n_planned"], control["n_present"], control["n_usable"]), (4, 3, 2))
        contrast = next(r for r in result["adjacent_contrasts"] if r["first_control"] == "k002_e000")
        self.assertEqual((contrast["n_planned"], contrast["n_usable"]), (4, 2))
        pairs = {r["seed"]: r for r in result["paired_components"] if r["first_control"] == "k002_e000"}
        self.assertEqual(pairs[10]["status"], "missing_network")
        self.assertEqual(pairs[20]["status"], "unresolved_or_invalid_spectrum")
        self.assertIsNone(pairs[10]["delta_log_beta"])
        self.assertNotIn("gamma_variance_secant_lower", pairs[30])

    def test_existing_control_intervals_and_adequacy_annotation_are_preserved(self):
        rows = fixture()
        reference = rows[0]
        groups = [dict(experiment="navigation", kind="frozen", control_id=reference["control_id"],
                       family_adequate=False, n_planned=4, mean_ratio=.7, mean_ratio_lower=.65, mean_ratio_upper=.75)]
        result = analyze(rows, groups, replicates=40)
        c = next(r for r in result["controls"] if r["control_id"] == reference["control_id"])
        self.assertFalse(c["family_adequate"])
        self.assertAlmostEqual(c["relative_variance_error_percent"], -30.)
        self.assertAlmostEqual(c["relative_variance_error_percent_lower"], -35.)
        self.assertAlmostEqual(c["relative_variance_error_percent_upper"], -25.)
        self.assertEqual(len(result["controls"]), 22)

    def test_zero_beta_difference_is_explicit_and_json_remains_finite(self):
        rows = fixture()
        for row in rows:
            row["beta"] = .3
        result = analyze(rows, replicates=30)
        for r in result["adjacent_contrasts"]:
            self.assertIsNone(r["gamma_information_secant"])
            self.assertIsNone(r["elasticity_difference"])
            self.assertTrue(r["denominator_interval_contains_zero"])
            self.assertEqual(r["gamma_information_secant_undefined_replicates"], 30)
        json.dumps(result, allow_nan=False)

    def test_csv_rows_are_supported_and_duplicate_seed_rows_refused(self):
        rows = fixture()
        result = analyze([{k: str(v) for k, v in row.items()} for row in rows], replicates=30)
        self.assertEqual(len(result["controls"]), 22)
        self.assertEqual(result["controls"][0]["n_usable"], 4)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze(rows+[rows[0]], replicates=30)

    def test_report_and_figure_are_descriptive_and_only_write_requested_output(self):
        result = analyze(fixture(), replicates=30)
        text = "\n".join(report_lines(result))
        self.assertIn("all 22 primary navigation controls and 19 adjacent", text)
        self.assertIn("not an independent Fisher-information estimate", text)
        self.assertIn("pointwise 95%", text)
        self.assertIn("existing CCDFs", text)
        with tempfile.TemporaryDirectory() as directory:
            path = plot(result, directory)
            self.assertEqual(path.name, "exp3_information_quality.png")
            self.assertEqual(list(Path(directory).iterdir()), [path])
            self.assertGreater(path.stat().st_size, 10000)


if __name__ == "__main__":
    unittest.main()
