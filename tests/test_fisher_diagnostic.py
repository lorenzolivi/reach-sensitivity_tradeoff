import json
import contextlib
import io
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from diagnostics.fisher_estimators import (
    Case, main, matrix_metrics, parse_args, perturbations, run_cell, sample, truth,
)
from rstlib.analysis.plot_fisher_estimators import (
    analyze, holm_adjust, paired_comparison, plot_tail_channel, prepare_tail_channel_rows,
)
from rstlib.core.front_instruments import fit_psd_fisher_matrix
from rstlib.core.io_utils import write_csv
from rstlib.core.measurement import truncated_pareto_fisher
from rstlib.core.tail_channel import tail_channel_consistency


class FisherDiagnosticTruthTests(unittest.TestCase):
    def test_gaussian_and_scalar_channel_match_known_fisher(self):
        gaussian = truth(Case("normal", family="gaussian"))["matrix"]
        np.testing.assert_allclose(gaussian, np.diag([1.0, 2.0]), atol=4e-6)
        for beta, width in ((0.03, 10.0), (0.4, 4.0)):
            measured = truth(Case("spectral", beta=beta, width=width))["matrix"][0, 0]
            self.assertAlmostEqual(measured, truncated_pareto_fisher(beta, 1.0, np.exp(width)), places=6)

    def test_alias_has_true_rank_four_and_quantization_loses_information(self):
        singular = truth(Case("alias", alias_strength=0.0))["matrix"]
        self.assertEqual(np.linalg.matrix_rank(singular, tol=1e-9), 4)
        lifted = singular + np.eye(5) * 0.001
        metrics = matrix_metrics(lifted, singular)
        self.assertFalse(metrics["rank_correct"])
        self.assertTrue(np.isnan(metrics["maximum_eigenvalue_relative_error"]))
        observed = truth(Case("atoms", quantization_bins=16))
        lost = observed["latent_matrix"] - observed["matrix"]
        self.assertGreaterEqual(float(np.linalg.eigvalsh(lost)[0]), -1e-8)
        self.assertGreater(float(np.trace(lost)), 0)

    def test_inverse_cdf_samples_are_continuous_and_quantization_is_explicit(self):
        case = Case("iid", beta=0.03, width=10.0)
        ref = truth(case)
        samples = sample(case, ref["grid"], ref["density"], 20000, np.random.default_rng(4))
        self.assertEqual(np.unique(samples).size, samples.size)
        self.assertAlmostEqual(float(np.var(samples)), ref["matrix"][0, 0], delta=0.15)
        atoms = Case("atoms", beta=0.03, width=10.0, quantization_bins=16)
        samples = sample(atoms, ref["grid"], ref["density"], 2000, np.random.default_rng(4))
        self.assertLessEqual(np.unique(samples).size, 16)

    def test_direction_design_identifies_all_fifteen_entries(self):
        _, directions = perturbations(Case("full"), 0.2)
        matrix = np.diag(np.arange(1.0, 6.0)) + 0.1
        responses = np.einsum("mi,ij,mj->m", directions, matrix, directions)
        fit = fit_psd_fisher_matrix(directions, responses, allow_signed_responses=True)
        self.assertEqual(fit["design_rank"], 15)
        np.testing.assert_allclose(fit["unconstrained_matrix"], matrix, atol=1e-12)

    def test_raw_negative_responses_are_not_selected_out(self):
        u = np.array([[1.0], [-1.0], [2.0]])
        fit = fit_psd_fisher_matrix(u, [-1.0, -1.0, -4.0], allow_signed_responses=True)
        self.assertEqual(fit["num_directions"], 3)
        self.assertAlmostEqual(fit["unconstrained_matrix"][0, 0], -1.0)
        self.assertFalse(fit_psd_fisher_matrix(u, [-1.0, -1.0, -4.0])["resolved"])


class FisherDiagnosticAnalysisTests(unittest.TestCase):
    def test_default_outputs_live_under_results_not_diagnostic_code(self):
        root = Path(__file__).resolve().parents[1] / "results" / "fisher_diagnostics"
        self.assertEqual(parse_args([]).output_dir.parent, root)

    def test_paired_sign_test_and_holm(self):
        result = paired_comparison(np.zeros(12), np.ones(12), rng=np.random.default_rng(1), bootstrap=100)
        self.assertAlmostEqual(result["p_sign"], 2/2**12)
        self.assertEqual(result["mean_error_difference"]["ci"], [-1.0, -1.0])
        self.assertEqual(holm_adjust([0.01, 0.02, None]), [0.03, 0.04, None])
        missing = paired_comparison([0.0, np.nan], [1.0, 1.0], rng=np.random.default_rng(1), bootstrap=100)
        self.assertFalse(missing["complete"])
        self.assertIsNone(missing["p_sign"])

    def test_equal_budget_and_shared_truth(self):
        result = run_cell(Case("budget", family="gaussian", center_multiplier=3), 64, 0.2,
                          replicas=2, grid_size=32, seed=4)
        rows = {row["method"]: row for row in result["rows"]}
        self.assertLessEqual(rows["fr_raw"]["evaluation_draws"], rows["kde_cross"]["evaluation_draws"])
        self.assertLess(rows["kde_cross"]["evaluation_draws"] - rows["fr_raw"]["evaluation_draws"], 20)
        self.assertEqual(result["reference"]["sample_fraction"], 0.75)
        for method, row in rows.items():
            self.assertEqual(row["replica"], 1)
            self.assertTrue(np.isfinite(row["relative_error"]))

    def test_cli_artifacts_reanalyze_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "diagnostic"
            args = ["--output-dir", str(root), "--cases", "gaussian", "--samples", "64",
                    "--radii", "0.2", "--replicates", "2", "--grid-size", "32",
                    "--bootstrap", "100", "--no-plot"]
            main(args)
            metadata = json.loads((root / "run_metadata.json").read_text())
            self.assertEqual(metadata["status"], "complete")
            source = "rstlib/core/tail_channel.py"
            expected = hashlib.sha256((Path(__file__).resolve().parents[1] / source).read_bytes()).hexdigest()
            self.assertEqual(metadata["source_sha256"][source], expected)
            before = (root / "matrices.npz").read_bytes()
            summary = analyze(root, make_plot=False, bootstrap=100)
            self.assertFalse(summary["analysis"]["automatic_estimator_selection"])
            self.assertEqual(before, (root / "matrices.npz").read_bytes())
            self.assertIn("Har-Shemesh", (root / "report.md").read_text())
            with self.assertRaises(SystemExit):
                main(args)
            with (root / "estimates.csv").open("a") as handle:
                handle.write((root / "estimates.csv").read_text().splitlines()[1] + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                analyze(root, make_plot=False, bootstrap=100)

    def test_tail_legacy_recovery_and_incomplete_values_are_explicit(self):
        row = dict(I_eff_schur="2", tail_mass="0.5", I_tail_quadrature="8")
        for missing in ({}, {"effective_bound_ratio": ""}, {"effective_bound_ratio": "nan"}):
            raw = {**row, **missing}
            snapshot = dict(raw)
            prepared = prepare_tail_channel_rows([raw])[0]
            self.assertEqual(prepared["effective_bound_ratio"], 0.5)
            self.assertEqual(prepared["effective_bound_status"], "violated")
            self.assertEqual(prepared["effective_bound_ratio_source"], "derived_from_archived_quantities")
            self.assertEqual(raw, snapshot)
            self.assertEqual(prepare_tail_channel_rows([prepared]), [prepared])
        for invalid in ({"I_eff_schur": None}, {"I_eff_schur": "-1"},
                        {"tail_mass": "0"}, {"tail_mass": "1.5"}, {"tail_mass": "invalid"},
                        {"I_tail_quadrature": "inf"}, {"I_tail_quadrature": "0"}):
            with self.subTest(invalid=invalid):
                prepared = prepare_tail_channel_rows([{**row, **invalid}])[0]
                self.assertIsNone(prepared["effective_bound_ratio"])
                self.assertEqual(prepared["effective_bound_status"], "not_evaluated")
                self.assertEqual(prepared["effective_bound_ratio_source"], "not_evaluated")
        self.assertIsNone(prepare_tail_channel_rows([{}])[0]["effective_bound_ratio"])

    def test_legacy_and_incomplete_csvs_report_and_plot_without_raw_rewrites(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--output-dir", str(root), "--cases", "gaussian", "--samples", "64",
                      "--radii", "0.2", "--replicates", "2", "--grid-size", "32",
                      "--bootstrap", "100", "--no-plot"])
            rows = tail_channel_consistency(betas=(0.1, 0.2, 0.4), widths=(10.0,), points=1025)
            for row in rows:
                del row["effective_bound_ratio"]
            raw_path = root / "tail_channel_consistency.csv"
            from rstlib.analysis.plotting import save_png
            for incomplete in (False, True):
                if incomplete:
                    rows[1]["I_eff_schur"] = ""
                    rows[-1]["I_tail_quadrature"] = "invalid"
                write_csv(raw_path, rows)
                raw_before = raw_path.read_bytes()
                summary = analyze(root, make_plot=False, bootstrap=100)
                derived = summary["tail_channel"]
                report = (root / "report.md").read_text()
                self.assertIn("not independent evidence or a stronger bound", report)
                self.assertIn("conditioning-limited precision", report)
                self.assertIn("finite-window crossover", report)
                self.assertIn("not the characteristic equation or its steerability scaling", report)
                if incomplete:
                    self.assertIsNone(derived[1]["effective_bound_ratio"])
                    self.assertIsNone(derived[-1]["effective_bound_ratio"])
                    self.assertIn("2/3 satisfied; 0/3 violated; 1/3 not evaluated", report)
                else:
                    self.assertTrue(all(r["effective_bound_ratio"] is not None for r in derived))
                with patch("rstlib.analysis.plotting.save_png", wraps=save_png) as saved:
                    plot_tail_channel(derived, root, dpi=60)
                self.assertEqual([ax.get_ylabel() for ax in saved.call_args.args[0].axes],
                                 [r"$A_{\mathcal{C}}$", r"$\ell_{\mathcal{C}}$", r"$r_{\mathcal{C}}$"])
                self.assertEqual(saved.call_args.args[0].axes[1].get_title(), "Matrix-bound check")
                panel = saved.call_args.args[0].axes[2]
                self.assertEqual(panel.get_title(), "Effective-information\nform")
                if incomplete:
                    self.assertTrue(np.isnan(panel.lines[0].get_ydata()[1]))
                    self.assertIn("2/6 not evaluated (gaps)", [text.get_text() for text in panel.texts])
                self.assertTrue((root / "tail_channel_consistency.png").is_file())
                self.assertEqual(raw_path.read_bytes(), raw_before)

    def test_tail_plot_with_no_evaluated_effective_checks(self):
        rows = tail_channel_consistency(betas=(0.2,), widths=(10.0,), points=513)
        for row in rows:
            del row["effective_bound_ratio"]
            del row["I_eff_schur"]
        with tempfile.TemporaryDirectory() as temporary:
            from rstlib.analysis.plotting import save_png
            with patch("rstlib.analysis.plotting.save_png", wraps=save_png) as saved:
                plot_tail_channel(rows, Path(temporary), dpi=60)
            panel = saved.call_args.args[0].axes[2]
            self.assertTrue(all(np.isnan(line.get_ydata()).all() for line in panel.lines[:-1]))
            self.assertIn("2/2 not evaluated (gaps)", [text.get_text() for text in panel.texts])

    def test_cli_rejects_duplicate_design_cells(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse_args(["--samples", "256", "256"])


if __name__ == "__main__":
    unittest.main()
