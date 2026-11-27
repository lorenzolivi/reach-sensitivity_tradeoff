import tempfile
import unittest
from pathlib import Path

import numpy as np

from rstlib.experiments.navigation_audit_reach import summarize_scores
from rstlib.experiments.navigation_fit_precision import summarize_fit_scores
from rstlib.experiments.navigation_pilot_report import reach_precision_report


class FitPrecisionTests(unittest.TestCase):
    def test_shared_test_streams_are_not_counted_three_times(self):
        test_scores = np.array([[.9, .8], [.8, .7], [.7, .6], [.6, .5]])
        fits = np.stack([test_scores - .01, test_scores, test_scores + .01])
        report = summarize_fit_scores([30., 100.], fits, .5, primary_tau=100.)
        conditional = summarize_scores([30., 100.], test_scores, .5, primary_tau=100.)
        self.assertEqual(report["n_fits"], 3)
        self.assertEqual(report["n_test_streams"], 4)
        self.assertEqual(report["degrees_of_freedom"], 3)
        for row, expected in zip(report["scores"], conditional["scores"]):
            np.testing.assert_allclose(row["simultaneous_interval"], expected["simultaneous_interval"])
            self.assertAlmostEqual(row["standard_error"], expected["standard_error"])
            self.assertAlmostEqual(row["between_fit_standard_deviation"], .01)

    def test_fit_variation_does_not_silently_change_conditional_prefix_gate(self):
        fits = np.array([[[.2, .1]] * 8, [[.8, .7]] * 8, [[.9, .9]] * 8])
        report = summarize_fit_scores([30., 100.], fits, .5, primary_tau=100.)
        self.assertEqual([p["status"] for p in report["requested_prefix_attainment"]],
                         ["attained", "attained"])
        for row in report["scores"]:
            self.assertGreater(row["between_fit_standard_deviation"], .3)
            self.assertLess(row["approximate_crossed_pointwise_interval"][0], .5)
            self.assertLess(row["conditional_test_standard_error"], 1e-15)
        self.assertIn("exclude repeated-fitting-stream", report["precision_scope"])

    def test_score_tensor_must_be_finite_and_crossed(self):
        for invalid in [np.zeros((3, 8)), np.zeros((1, 8, 2)), np.zeros((3, 1, 2)),
                        np.full((3, 8, 2), np.nan)]:
            with self.assertRaises(ValueError):
                summarize_fit_scores([30., 100.], invalid, .5, primary_tau=100.)


class PrecisionArchiveTests(unittest.TestCase):
    def _report(self, root, **arrays):
        path = root / "measurements" / "c_s1_kernel.npz"
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, model_sha256="sha", taus=[30., 100.], train_samples=16384, **arrays)
        return reach_precision_report(root, {"profile": "smoke", "shared": {"kernel_threshold": .5}},
            [dict(candidate_id="c", seed=1, origin_model_sha256="sha")],
            [dict(candidate_id="c", seed=1, status="complete")])

    def test_three_fit_archive_and_legacy_archive_remain_readable(self):
        scores = np.array([[.9, .8], [.85, .75], [.8, .7]])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = self._report(root, scores=scores)
            self.assertEqual(report["networks"][0]["n_fits"], 1)
            fits = np.stack([scores - .01, scores, scores + .01])
            report = self._report(root, scores=fits.mean(axis=0), fit_scores=fits)
            row = report["networks"][0]
            self.assertEqual(row["n_fits"], 3)
            self.assertEqual(row["total_fit_samples"], 49152)
            self.assertEqual(row["train_samples_per_fit"], 16384)

    def test_inconsistent_archive_means_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "mean individual fit scores"):
                self._report(Path(temporary), scores=np.ones((8, 2)), fit_scores=np.zeros((3, 8, 2)))


if __name__ == "__main__":
    unittest.main()
