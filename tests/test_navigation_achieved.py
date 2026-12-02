"""Scientific guards for achieved objectives at frozen navigation choices."""
from copy import deepcopy
from hashlib import sha256
import tempfile
from pathlib import Path
import unittest

from rstlib.analysis.navigation_achieved import summarize_achieved, write_achieved
from rstlib.core.navigation_storage import read_json
from rstlib.core.rnn_navigation import navigation_config


def record(candidate, seed, stability, vector=(.2, -.1)):
    return dict(candidate_id=candidate, seed=seed, information=1/stability,
        beta=.4, task_score=.9, origin_task_score=.9, numerical_resolved=True,
        origin_numerical_resolved=True, optimizer_state_complete=True,
        stationary=True, support_valid=True, gain_kappa=vector[0], gain_eta=vector[1],
        horizon=dict(status="exact", lower=10., upper=10.))


def design(seeds=(1, 2, 3, 4)):
    return dict(validation_seeds=list(seeds), config=navigation_config(),
        requirements=[dict(id="comfortable", minimum_horizon=10., minimum_stability=.1)],
        selections=[dict(requirement_id="comfortable", predicted_feasible=True,
                         selected_candidate_id="selected")],
        comparators=dict(reach=dict(selected_candidate_id="reference")),
        candidates=[dict(candidate_id="selected", kappa_act=.1, eta_G=.2),
                    dict(candidate_id="reference", kappa_act=.2, eta_G=.1)])


class NavigationAchievedTests(unittest.TestCase):
    def test_relative_stability_is_mean_of_paired_ratios(self):
        frozen = design()
        rows = [record(key, seed, stability) for seed in range(1, 5)
                for key, stability in (("selected", 2. if seed % 2 else 4.),
                                       ("reference", 1. if seed % 2 else 4.))]
        report = summarize_achieved(rows, frozen, frozen["validation_seeds"])
        relative = report["contrasts"][0]["stability_relative_difference"]
        self.assertEqual(relative["mean_interval"], [.5, .5])
        self.assertNotAlmostEqual(relative["mean_interval"][0], 3./2.5-1)

    def test_pairing_removes_common_seed_variation(self):
        frozen = design()
        rows = [record(key, seed, multiplier*seed)
                for seed in range(1, 5)
                for key, multiplier in (("selected", 2.), ("reference", 1.))]
        report = summarize_achieved(list(reversed(rows)), frozen, frozen["validation_seeds"])
        relative = report["contrasts"][0]["stability_relative_difference"]
        self.assertEqual(relative["mean_confidence_interval"], [1., 1.])
        self.assertEqual(report, summarize_achieved(rows, frozen, frozen["validation_seeds"]))

    def test_signed_vectors_cancel_before_norm(self):
        frozen = design()
        rows = [record(key, seed, 1., ((-1.)**seed, 0.))
                for seed in range(1, 5) for key in ("selected", "reference")]
        report = summarize_achieved(rows, frozen, frozen["validation_seeds"])
        self.assertEqual(report["controls"][0]["gain"]["norm_of_mean_vector"], 0.)
        self.assertEqual(report["contrasts"][0]["gain_difference"]["confidence_interval"], [0., 0.])

    def test_missing_response_does_not_remove_resolved_stability(self):
        frozen = design()
        rows = [record(key, seed, 1.) for seed in range(1, 5) for key in ("selected", "reference")]
        rows[0]["response_numerical_resolved"] = False
        report = summarize_achieved(rows, frozen, frozen["validation_seeds"])
        contrast = report["contrasts"][0]
        self.assertEqual(contrast["stability_relative_difference"]["n_resolved"], 4)
        self.assertEqual(contrast["gain_difference"]["n_resolved"], 3)
        self.assertEqual(contrast["gain_difference"]["n_planned"], 4)
        self.assertEqual(contrast["gain_difference"]["unresolved_seed_ids"], [1])
        self.assertFalse(contrast["gain_difference"]["usable"])
        self.assertEqual(len(report["pairs"]), 4)
        self.assertFalse(report["pairs"][0]["response_pair_resolved"])
        self.assertTrue(report["pairs"][0]["stability_pair_resolved"])

    def test_zero_information_stays_unresolved_and_poor_conditions_stay_counted(self):
        frozen = design()
        rows = [record(key, seed, 1.) for seed in range(1, 5) for key in ("selected", "reference")]
        rows[0]["information"] = 0.
        rows[2]["stationary"] = False
        report = summarize_achieved(rows, frozen, frozen["validation_seeds"])
        stability = report["contrasts"][0]["stability_relative_difference"]
        self.assertEqual(stability["n_resolved"], 3)
        self.assertEqual(stability["unresolved_seed_ids"], [1])
        self.assertIsNone(report["pairs"][0]["relative_stability_difference"])
        self.assertIn(2, stability["resolved_seed_ids"])

    def test_unrelated_failed_control_does_not_remove_any_pair(self):
        frozen = design()
        rows = [record(key, seed, 1.) for seed in range(1, 5) for key in ("selected", "reference")]
        rows.append(dict(candidate_id="other", seed=1, numerical_resolved=False))
        report = summarize_achieved(rows, frozen, frozen["validation_seeds"])
        self.assertEqual(report["contrasts"][0]["stability_relative_difference"]["n_resolved"], 4)

    def test_duplicate_or_unplanned_records_are_rejected(self):
        frozen = design()
        rows = [record("selected", 1, 1.)]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_achieved(rows+deepcopy(rows), frozen, frozen["validation_seeds"])
        with self.assertRaisesRegex(ValueError, "unplanned"):
            summarize_achieved([record("selected", 9, 1.)], frozen, frozen["validation_seeds"])
        with self.assertRaisesRegex(ValueError, "frozen order"):
            summarize_achieved(rows, frozen, [4, 3, 2, 1])

    def test_registered_overlap_and_saved_provenance(self):
        frozen = design()
        rows = [record(key, seed, 1.) for seed in range(1, 5) for key in ("selected", "reference")]
        evaluation = dict(validation_bank_gain=dict(candidates=[]),
            fiber_validation=dict(comparisons=[dict(requirement_id="comfortable",
                candidate_id="selected", reference_candidate_id="reference")]))
        report = summarize_achieved(rows, frozen, frozen["validation_seeds"], evaluation)
        self.assertTrue(report["contrasts"][0]["overlaps_registered_fiber_contrast"])
        with tempfile.TemporaryDirectory() as temporary:
            paper = Path(temporary)/"paper"
            paths = write_achieved(report, Path(temporary), dpi=400, paper_dir=paper)
            self.assertEqual(len(paths), 7)
            self.assertTrue(all(path.exists() for path in paths))
            provenance = read_json(Path(temporary)/"navigation_achieved_sources.json.gz")
            self.assertEqual(len(provenance["artifact_sha256"]), 6)
            self.assertEqual(read_json(paths[0])["n_planned"], 4)
            expected = {"exp3_achieved_stability.png", "exp3_achieved_response.png"}
            figures = {path.name: path for path in paths if path.suffix == ".png"}
            self.assertEqual(set(figures), expected)
            for directory in (Path(temporary), paper):
                self.assertEqual({path.name for path in directory.glob("*.png")}, expected)
            exports = provenance["manuscript_exports"]
            self.assertEqual(set(exports), expected)
            for name, path in figures.items():
                published = paper/name
                contents = published.read_bytes()
                self.assertEqual(contents, path.read_bytes())
                digest = sha256(contents).hexdigest()
                self.assertEqual(provenance["artifact_sha256"][name], digest)
                self.assertEqual(exports[name], {"path": str(published), "sha256": digest})
            self.assertEqual(len({item["sha256"] for item in exports.values()}), 2)
            self.assertNotIn("manuscript_export", provenance)


if __name__ == "__main__":
    unittest.main()
