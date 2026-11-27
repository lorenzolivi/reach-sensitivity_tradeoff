"""Supplementary review: no selection, cumulative events, immutable primary artifacts."""

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from rstlib.analysis import plot_rnn_decoupling as analysis
from rstlib.analysis import rnn_decoupling_review as review
from rstlib.core.decoupling_inference import plan, replica_seed
from rstlib.core.io_utils import write_csv, write_json
from test_rnn_decoupling_diagnostic import known_rows, tiny_config


def measured_rows(cfg):
    rows = known_rows(cfg)
    for row in rows:
        row["population_turnover_fraction"] = .01
    return rows


def artifact_fixture(root):
    cfg = tiny_config()
    rows = measured_rows(cfg)
    for c in range(len(cfg["control_values"])):
        for r in range(cfg["replicas"]):
            center = next(x for x in rows if x["control_index"] == c and x["replica"] == r and x["branch"] == "center")
            for branch in ("early", "origin"):
                rows.append({**center, "branch": branch, "elapsed_updates": 0, "population_turnover_fraction": .5})
    kicks = {"early": 0., "origin": 0., "center": 0., "sham": cfg["sham_step"],
             **{f"a{a}_{s:+d}": a*s for a in cfg["amplitudes"] for s in (-1, 1)}}
    (root/"spectra").mkdir()
    for i, row in enumerate(rows):
        row.update(control=cfg["control_values"][row["control_index"]],
                   seed=replica_seed(cfg, row["replica"]), kick=kicks[row["branch"]], spectrum=f"spectra/{i}.npz")
        y = np.linspace(.2, 3., cfg["hidden_size"])-row["kick"]
        np.savez_compressed(root/row["spectrum"], tau_all=np.tile(cfg["tau_min"]*np.exp(y), (4, 1)),
                            mask_active=np.ones(cfg["hidden_size"], dtype=bool))
    write_json(root/"resolved_config.json", cfg)
    write_json(root/"planning.json", plan(cfg))
    write_json(root/"run_metadata.json", dict(status="complete", device="fixture"))
    write_json(root/"failures.json", dict(failures=[], networks=[dict(control_index=c, replica=r, status="complete")
               for c in range(len(cfg["control_values"])) for r in range(cfg["replicas"])]))
    write_csv(root/"windows.csv", rows)
    return cfg


class ReviewArithmeticTests(unittest.TestCase):
    def test_w1_exact_with_unequal_samples_ties_and_shape_change(self):
        self.assertAlmostEqual(review.empirical_w1([0, 1], [2, 3]), 2.)
        self.assertAlmostEqual(review.empirical_w1([0, 0, 2], [1, 1]), 1.)
        self.assertAlmostEqual(review.empirical_w1([-1, 1], [0, 0]), 1.)
        self.assertAlmostEqual(review.empirical_w1([0, 0, 1], [0, 0, 1]), 0.)
        with self.assertRaises(ValueError):
            review.empirical_w1([], [1.])
        with self.assertRaises(ValueError):
            review.empirical_w1([np.nan], [1.])

    def test_model_mean_derivative_is_negative_curvature(self):
        from rstlib.core.measurement import truncated_pareto_fisher
        width = np.log(12000.)
        self.assertAlmostEqual(review.model_mean_log(0., width), width/2)
        for beta in (.001, .1, .5, 1.):
            step = 1e-6
            derivative = (review.model_mean_log(beta+step, width)-review.model_mean_log(beta-step, width))/(2*step)
            self.assertAlmostEqual(derivative, -truncated_pareto_fisher(beta, 10., 120000.), places=5)

    def test_fit_free_missing_stays_in_denominator_and_hashes_raw_spectra(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = artifact_fixture(root)
            with (root/"windows.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            result = review.fit_free_review(root, rows, cfg)
            self.assertEqual(len(result["rows"]), len(cfg["control_values"])*cfg["replicas"])
            self.assertEqual(len(result["spectrum_sha256"]), 4*len(result["rows"]))
            self.assertAlmostEqual(result["cells"][0]["metrics"]["w1_per_control"]["median"], 1.)
            rows = [r for r in rows if not (r["control_index"] == "0" and r["replica"] == "0" and r["branch"] == "a0.04_+1")]
            missing = review.fit_free_review(root, rows, cfg)
            self.assertEqual(missing["contrasts"][0]["missing_sensitivity"]["n_missing"], 1)
            self.assertEqual(missing["cells"][0]["metrics"]["w1_per_control"]["n_planned"], cfg["replicas"])

    def test_median_keeps_extreme_values_and_planned_missing_count(self):
        values = [-.3]*7 + [4.5, float("nan")]
        result = review.median_interval(values, np.random.default_rng(1), 1000, .95)
        self.assertEqual(result["n_planned"], 9)
        self.assertEqual(result["n_finite"], 8)
        self.assertAlmostEqual(result["median"], -.3)
        self.assertIsNotNone(result["ci"])
        self.assertIsNone(review.median_interval([np.nan], np.random.default_rng(1), 10, .95)["median"])
        self.assertIsNone(review.median_interval([1.], np.random.default_rng(1), 10, .95)["ci"])

    def test_pullback_uses_paired_seeds_and_separate_reproducible_rng(self):
        cfg = tiny_config()
        cfg.update(replicas=5, bootstrap=1000)
        narrow = np.array([8., 4., 12., 2., 900.])
        broad = np.array([1., 3., 2., 4., 100.])
        rows = [dict(control_index=c, replica=r, fitted_pullback=value)
                for c, values in enumerate((narrow, narrow/2, broad))
                for r, value in enumerate(values)]
        result = review.pullback_summary(list(reversed(rows)), cfg)
        self.assertEqual(result["cells"][0]["fitted_pullback"]["median"], 8.)
        self.assertEqual(result["cells"][0]["fitted_pullback"]["n_finite"], 5)
        ratio = result["endpoint_ratio"]
        self.assertAlmostEqual(ratio["ratio_of_medians"], 8./3.)
        self.assertNotEqual(ratio["ratio_of_medians"], np.median(narrow/broad))
        self.assertEqual((ratio["n_complete"], ratio["n_missing"], ratio["n_decreases"]), (5, 0, 4))
        rng = np.random.default_rng(cfg["seed"]+93000000)
        indices = rng.integers(0, 5, size=(cfg["bootstrap"], 5))
        expected = np.quantile(np.median(narrow[indices], axis=1)/np.median(broad[indices], axis=1),
                               [(1-cfg["confidence"])/2, (1+cfg["confidence"])/2])
        np.testing.assert_array_equal(ratio["ci"], expected)
        self.assertEqual(result, review.pullback_summary(rows, cfg))
        self.assertNotIn("p_value", ratio)

    def test_pullback_missing_and_zero_denominator_remain_explicit(self):
        cfg = tiny_config()
        rows = [dict(control_index=c, replica=r, fitted_pullback=2.-c/2)
                for c in range(3) for r in range(2)]
        rows[0].pop("fitted_pullback")
        result = review.pullback_summary(rows, cfg)
        self.assertEqual(result["cells"][0]["fitted_pullback"]["n_planned"], 2)
        self.assertEqual(result["cells"][0]["fitted_pullback"]["n_finite"], 1)
        self.assertEqual(result["endpoint_ratio"]["n_missing"], 1)
        self.assertIsNone(result["endpoint_ratio"]["ci"])
        empty = review.pullback_summary([], cfg)
        self.assertEqual(empty["endpoint_ratio"]["n_missing"], 2)
        self.assertIsNone(empty["endpoint_ratio"]["ratio_of_medians"])
        rows[0]["fitted_pullback"] = 2.
        rows[-1]["fitted_pullback"] = 0.
        mixed = review.pullback_summary(rows, cfg)["endpoint_ratio"]
        self.assertEqual(mixed["ratio_of_medians"], 4.)
        self.assertGreater(mixed["undefined_bootstrap_draws"], 0)
        self.assertIsNone(mixed["ci"])
        rows[-2]["fitted_pullback"] = 0.
        self.assertIsNone(review.pullback_summary(rows, cfg)["endpoint_ratio"]["ratio_of_medians"])
        rows[-1]["fitted_pullback"] = -1.
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            review.pullback_summary(rows, cfg)

    def test_cumulative_counts_deduplicate_branches_and_independent_seeds(self):
        cfg = tiny_config()
        rows = measured_rows(cfg)
        for x in rows:
            if x["control_index"] == 0 and x["replica"] == 0:
                if x["branch"] == "center" and x["elapsed_updates"] in (4, 8):
                    x["population_turnover_fraction"] = .3
                if x["branch"] == "sham" and x["elapsed_updates"] == 12:
                    x["population_turnover_fraction"] = .4
        rows.append(dict(control_index=0, replica=1, branch="origin", elapsed_updates=0, population_turnover_fraction=.9))
        census, events = review.turnover_census(rows, cfg)
        cells = [x for x in census if x["control_index"] == 0]
        self.assertEqual([x["branches_flagged_at_time"] for x in cells], [1, 1, 1])
        self.assertEqual([x["branches_flagged_cumulative"] for x in cells], [1, 1, 2])
        self.assertEqual([x["seeds_flagged_cumulative"] for x in cells], [1, 1, 1])
        self.assertEqual(len(events), 2)
        self.assertEqual([x["first_observed_time"] for x in events], [4, 12])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            review.turnover_census(rows+rows[:1], cfg)

    def test_missing_or_legacy_turnover_is_not_event_free(self):
        cfg = tiny_config()
        rows = measured_rows(cfg)
        for x in rows:
            if x["control_index"] == 0 and x["replica"] == 0 and x["branch"] == "center":
                x["population_turnover_fraction"] = .2  # Strictly greater is flagged.
            if x["control_index"] == 0 and x["replica"] == 1 and x["branch"] == "sham":
                x.pop("population_turnover_fraction")
        census, _ = review.turnover_census(rows, cfg)
        final = next(x for x in census if x["control_index"] == 0 and x["elapsed_updates"] == 12)
        self.assertEqual(final["branches_flagged_cumulative"], 0)
        self.assertEqual(final["branches_unknown_cumulative"], 1)
        self.assertEqual(final["seeds_unknown_cumulative"], 1)
        self.assertEqual(final["seed_event_fraction_bounds"], [0., .5])

    def test_later_event_does_not_mark_primary_or_change_registered_results(self):
        cfg = tiny_config()
        rows = measured_rows(cfg)
        for x in rows:
            if x["control_index"] == 0 and x["replica"] == 0 and x["elapsed_updates"] == 12:
                x["population_turnover_fraction"] = .4
        responses = analysis.response_table(rows, cfg)
        registered = analysis.summarize(responses, cfg)
        before = copy.deepcopy(registered)
        result = review.summarize_review(rows, responses, cfg, registered)
        self.assertFalse(any(x["high_turnover_by_primary"] for x in result["primary_rows"]))
        self.assertTrue(result["turnover_events"])
        self.assertEqual(registered, before)
        self.assertEqual(analysis.summarize(responses, cfg), registered)
        self.assertEqual(result["registered_primary_contrasts_supported"], registered["primary_contrasts_supported"])

    def test_primary_event_is_marked_without_excluding_the_response(self):
        cfg = tiny_config()
        rows = measured_rows(cfg)
        for x in rows:
            if x["control_index"] == 0 and x["replica"] == 0 and x["elapsed_updates"] == 8:
                x["population_turnover_fraction"] = .4
        responses = analysis.response_table(rows, cfg)
        result = review.summarize_review(rows, responses, cfg, analysis.summarize(responses, cfg))
        self.assertEqual(sum(x["high_turnover_by_primary"] for x in result["primary_rows"]), 1)
        self.assertEqual(result["cells"][0]["signed_gain"]["n_finite"], cfg["replicas"])


class ReviewArtifactTests(unittest.TestCase):
    def test_paper_labels_use_symbols_instead_of_estimator_formulas(self):
        import csv
        from matplotlib.figure import Figure

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = artifact_fixture(root)
            with (root/"windows.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            responses = analysis.response_table(rows, cfg)
            registered = analysis.summarize(responses, cfg)
            result = review.summarize_review(rows, responses, cfg, registered)
            result["fit_free"] = review.fit_free_review(root, rows, cfg)
            labels = {}

            def capture(fig, path, **kwargs):
                if fig.axes:
                    ax = fig.axes[0]
                    labels[Path(path).stem] = (ax.get_xlabel(), ax.get_ylabel(),
                                              ax.get_legend_handles_labels()[1])

            with mock.patch.object(Figure, "savefig", autospec=True, side_effect=capture):
                review.render_paper_panels(result, cfg, registered, root)
            expected = dict(spectrum=r"$q_{0.95}(\tau)$", information=r"$\widehat V$",
                            response=r"$\widehat g_z$", law_motion=r"$\widehat r_\mu,\ \widehat r_W$")
            for name, ylabel in expected.items():
                self.assertEqual(labels[f"exp1_{name}"][:2], (r"$\widehat\beta_T$", ylabel))
            self.assertEqual(labels["exp1_information"][2], [r"$\mathcal{I}_c$", "Model ceiling"])
            self.assertEqual(labels["exp1_law_motion"][2], [r"$\widehat r_\mu$", r"$\widehat r_W$"])

    def test_supplement_only_preserves_primary_bytes_and_logs_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact_fixture(root)
            analysis.analyze(root)
            original_names = ["resolved_config.json", "planning.json", "run_metadata.json", "failures.json",
                              "windows.csv", "responses.csv", "summary.json", "report.md",
                              "rnn_decoupling.png", "rnn_decoupling_timecourses.png"]
            original_paths = [root/n for n in original_names]+list((root/"spectra").glob("*.npz"))
            hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in original_paths}
            from matplotlib.figure import Figure
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                    Figure, "legend", autospec=True, side_effect=Figure.legend) as legend:
                analysis.main([str(root), "--supplement-only", "--paper-dir", str(root/"paper")])
            handles = legend.call_args.kwargs["handles"]
            cfg = json.loads((root/"resolved_config.json").read_text())
            self.assertEqual([h.get_label() for h in handles],
                             [rf"$\eta_G={v:g}$" for v in cfg["control_values"]])
            self.assertEqual([h.get_color() for h in handles],
                             ["#247a78", "#ce7730", "#725c9c", "#336eaa"][:len(handles)])
            self.assertTrue(all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in hashes.items()))
            supplement = json.loads((root/"supplementary_summary.json").read_text())
            self.assertTrue(all(name.endswith(".png") for name in supplement["figure_files"]))
            self.assertFalse(list(root.rglob("*.pdf")))
            self.assertIn("rstlib/analysis/rnn_decoupling_review.py", supplement["provenance"]["source_sha256"])
            self.assertEqual(supplement["provenance"]["input_sha256"]["summary.json"], hashes[root/"summary.json"])
            report = (root/"supplementary_report.md").read_text()
            self.assertIn("post-hoc", report)
            self.assertIn("no transition-excluded estimate", report)
            self.assertIn("[exit] status=0", (root/"analysis_review.log").read_text())
            self.assertTrue((root/"rnn_decoupling_seed_review.png").is_file())
            from PIL import Image
            for panel in ("spectrum", "information", "response", "law_motion", "control_legend"):
                name = f"exp1_{panel}.png"
                self.assertEqual((root/name).read_bytes(), (root/"paper"/name).read_bytes())
                with Image.open(root/f"exp1_{panel}.png") as image:
                    self.assertAlmostEqual(image.info["dpi"][0], 400., places=1)
            self.assertTrue(all(p.suffix == ".png" for p in (root/"paper").iterdir()))
            self.assertTrue((root/"supplementary_law_motion.csv").is_file())
            self.assertEqual(len(supplement["fit_free"]["contrasts"]), 2)
            self.assertIn("Derived Fitted-Law Pullback", report)
            self.assertIn("fitted_pullback", (root/"supplementary_seed_responses.csv").read_text().splitlines()[0])
            pullback = supplement["pullback"]
            self.assertEqual(pullback["source_column"], "responses.csv:fitted_pullback")
            self.assertEqual(pullback["bootstrap_seed"], cfg["seed"]+93000000)
            self.assertEqual(pullback["endpoint_ratio"]["n_complete"], cfg["replicas"])
            self.assertIsNotNone(pullback["endpoint_ratio"]["ci"])
            archived = json.loads((root/"summary.json").read_text())
            archived["primary_contrasts_supported"] = not archived["primary_contrasts_supported"]
            write_json(root/"summary.json", archived)
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                analysis.analyze(root, supplement_only=True)
            (root/"windows.csv").write_text((root/"windows.csv").read_text()+"\n")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                analysis.main([str(root), "--supplement-only"])
            self.assertIn("input hashes changed", (root/"analysis_review.log").read_text())
            self.assertIn("[exit] status=1", (root/"analysis_review.log").read_text())
