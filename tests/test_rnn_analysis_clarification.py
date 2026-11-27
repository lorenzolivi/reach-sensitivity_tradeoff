"""Missing-sign bounds and publication output for the current paper analyses."""

import itertools
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
from PIL import Image

from plot import export_response_figures
from rstlib.analysis import plot_rnn_response as analysis


def fixture():
    return dict(seed=7, evaluation_seeds=16, minimum_evaluation_seeds=2,
                minimum_evaluation_reliability_fraction=.9, confidence=.95,
                bootstrap=30, control_values=[.003, .081],
                kernel_taus=[30, 1000, 3000], reach_primary_taus=[1000, 3000])


class ReachSensitivityTests(unittest.TestCase):
    def test_sign_envelope_against_exhaustive_assignments_including_ties(self):
        for values in ([1, 1, -1, None, None], [0, None], [None, None], [1, 0, -1]):
            known = [v for v in values if v is not None]
            ps = []
            for signs in itertools.product((-1, 0, 1), repeat=values.count(None)):
                nonzero = [v for v in [*known, *signs] if v]
                ps.append(analysis.exact_binomial_two_sided(sum(v > 0 for v in nonzero), len(nonzero)) if nonzero else 1.)
            self.assertEqual(analysis.sign_missing_sensitivity(values)["worst_case_two_sided_p"], max(ps))

    def test_declared_two_cell_holm_and_original_missing_policy_preserved(self):
        cfg = fixture()
        rows = []
        for tau in cfg["kernel_taus"]:
            for i in range(16):
                for c in range(2):
                    score = 0. if c == 0 else (-1. if i == 0 and tau == 1000 else 1.)
                    if i == 4 and c == 0:
                        score = None
                    rows.append(dict(phase="validation", seed=1000007+i, control_index=c, tau=tau, score=score))
        result = analysis.kernel_contrasts(rows, cfg)
        short, a, b = result["cells"]
        self.assertIsNone(short["worst_case_holm_sign_p"])
        self.assertIsNone(a["exact_two_sided_sign_p"])
        self.assertIsNone(a["holm_sign_p"])
        self.assertAlmostEqual(a["worst_case_holm_sign_p"], .004180908203125)
        self.assertAlmostEqual(b["worst_case_holm_sign_p"], .00103759765625)
        self.assertEqual(a["missing_outcome_sensitivity"]["n_planned"], 16)


class PublicationFigureTests(unittest.TestCase):
    def test_default_400_dpi_png_only_and_source_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            fig, ax = plt.subplots(figsize=(2, 1))
            ax.set_xlabel(r"$\eta_G$")
            paths = []
            for name in ("responses", "adaptive_commands"):
                paths += analysis.save_figure(fig, p/f"exp2_rnn_{name}.png")
            plt.close(fig)
            with Image.open(paths[0]) as im:
                self.assertEqual(im.size, (800, 400))
                self.assertAlmostEqual(im.info["dpi"][0], 400, delta=.01)
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(path.suffix == ".png" for path in paths))
            self.assertFalse(list(p.glob("*.pdf")))
            for name in ("resolved_config", "source_hashes", "frozen_predictions", "analysis_summary"):
                (p/f"{name}.json").write_text("{}")
            dest = p/"paper"
            self.assertEqual(export_response_figures(paths[:1], p, dest), [])
            self.assertFalse(dest.exists())
            exports = export_response_figures([path for path in paths if path.suffix == ".png"], p, dest)
            self.assertEqual(len(exports), 3)
            self.assertEqual(paths[0].read_bytes(), (dest/paths[0].name).read_bytes())
            self.assertTrue(all(path.suffix == ".png" for path in dest.iterdir()))
            self.assertEqual(exports[-1].parent, p)
            provenance = json.loads(exports[-1].read_text())
            self.assertEqual(len(provenance["source_sha256"]), 4)
            self.assertEqual(len(provenance["figure_sha256"]), 2)


if __name__ == "__main__":
    unittest.main()
