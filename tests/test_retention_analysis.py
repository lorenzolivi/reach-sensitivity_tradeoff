import math
import unittest

import numpy as np

from diagnostics.canonical_scaling_exchange import unit_bootstrap
from diagnostics.retention_analysis import analyze, report_lines


def fixture():
    rows = []
    for seed in range(3):
        for cid, tau, stability in (("narrow", 100., .4), ("broad", 300., .2)):
            for budget in (100, 400):
                horizon = tau*math.log(math.sqrt(budget)/.5)
                rows.append(dict(measurement_set="navigation_bank", control_id=cid, seed=seed,
                    budget=budget, curve_id=f"{cid}:{seed}", taus=np.repeat(tau, 8),
                    status="complete", horizon=horizon, horizon_lower=horizon*.9,
                    horizon_upper=horizon*1.1, uncertainty_lower=horizon*.8,
                    uncertainty_upper=horizon*1.2, horizon_censored=False, horizon_status="interval",
                    stability_registered=stability, spectrum_scope="fixture", source_role="fixture"))
    bundle = dict(window=(10., 1000.), ks_tolerance=.15, beta_floor=.02, beta_upper=2.,
                  front=["narrow", "broad"])
    return dict(records=rows, inputs=[], metadata={}), bundle


def tail(tau, *args, **kwargs):
    resolved = float(np.mean(tau)) < 200
    return dict(beta=.5 if resolved else 0., resolved=resolved, flagged=False if resolved else None,
                ks=.05 if resolved else math.nan, window_mass=1., information=2. if resolved else math.nan)


class RetentionAnalysisTests(unittest.TestCase):
    def run_fixture(self, sources, bundle):
        return analyze(sources, bundle, kappa=2., replicates=100, rng=np.random.default_rng(1),
                       tail_quantities=tail, bootstrap=unit_bootstrap)

    def test_heldout_predictions_recover_known_bridge_and_keep_unresolved_beta(self):
        sources, bundle = fixture()
        result = self.run_fixture(sources, bundle)
        self.assertEqual(len(result["predictions"]), 12)
        for row in result["predictions"]:
            self.assertAlmostEqual(row["predicted_horizon"], row["horizon"], places=6)
            self.assertNotIn(row["seed"], row["calibration_seed_ids"])
            self.assertAlmostEqual(row["common_log_b"], math.log(.5))
            if row["control_id"] == "broad":
                self.assertEqual(row["canonical_prediction_status"], "unavailable")
                self.assertEqual(row["prediction_status"], "resolved")
        for row in result["exchange"]:
            if row["stability_axis"] == "registered":
                self.assertAlmostEqual(row["exchange_residual"], 0., places=10)
                self.assertEqual(row["uncensored_pairs"], 3)
            else:
                self.assertEqual(row["uncensored_pairs"], 0)
        self.assertEqual(len(result["calibrations"][0]["per_seed_log_b"]), 3)

    def test_unavailable_and_censored_records_stay_in_denominators(self):
        sources, bundle = fixture()
        sources["records"][0].update(horizon=math.nan, horizon_censored=True,
                                    horizon_status="right_censored", horizon_upper=None)
        sources["records"][1].update(taus=None, status="missing_spectrum")
        result = self.run_fixture(sources, bundle)
        self.assertEqual(len(result["predictions"]), 12)
        missing = [r for r in result["predictions"] if r["prediction_status"] == "unavailable_spectrum"]
        self.assertEqual(len(missing), 1)
        fit = result["calibrations"][0]
        self.assertEqual((fit["planned_records"], fit["spectra_available"]), (12, 11))
        self.assertEqual(fit["n_censored_records"], 1)
        self.assertEqual(fit["n_point_records"], 10)
        self.assertEqual(sum(r["planned"] for r in result["summaries"]), 12)

    def test_experimental_notation_and_existing_ccdf_evidence_are_explicit(self):
        sources, bundle = fixture()
        result = self.run_fixture(sources, bundle)
        text = "\n".join(report_lines(result, lambda x, *args: str(x), lambda *args: str(args)))
        for token in (r"\widehat{\mathcal R}_N", r"\widehat{\mathcal S}_{\mathrm F,c}", r"\widehat{\mathcal E}_{ab}"):
            self.assertIn(token, text)
        self.assertIn("already display CCDFs", text)
        self.assertIn("same calibrated b without refitting", text)
        self.assertIn("not a reconstruction", text)


if __name__ == "__main__":
    unittest.main()
