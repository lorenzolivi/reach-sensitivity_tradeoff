import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from diagnostics.retention_sources import (
    load_retention_sources, POOLED_CONTRACT, EXCHANGE_CONTRACT,
)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as stream:
        json.dump(obj, stream)


def receipt(job, name, result):
    state = dict(_artifacts={name: hashlib.sha256((job/name).read_bytes()).hexdigest()}, result=result)
    canonical = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
    save_json(job/"terminal.json.gz", dict(state=state, state_sha256=hashlib.sha256(canonical).hexdigest()))


def fixture(root, *, long_drive=True, invalid=False):
    development = root/"development"
    save_json(development/"resolved_config.json.gz", dict(profile="full"))
    spectrum = development/"measurements/c0_s7_frozen.npz"
    spectrum.parent.mkdir(parents=True)
    np.savez(spectrum, tau_all=np.array([1., 20., 200000.]), model_sha256=np.array("same-model"))
    record = dict(origin_model_sha256="same-model", reach_endpoint_contract=POOLED_CONTRACT,
                  kernel_train_samples_per_fit=49152, kernel_measurement_status="complete",
                  beta_diagnostic=.3, information_diagnostic=4.,
                  reach_precision=dict(total_fit_samples=49152, descriptive_log_tau_interpolation=1234.,
                      mean_horizon=dict(lower=1000., upper=1780., status="interval"),
                      uncertainty_horizon=dict(lower=300., upper=None, status="right_censored")))
    bundle = dict(networks=[dict(kind="frozen", control_id="c0", seed=7, spectrum=str(spectrum), record=record)])
    if long_drive:
        job = development/"jobs/lyapunov/c0_s7/origin_float32"
        job.mkdir(parents=True)
        name = "matched_spectrum_000524288.npz"
        tau = np.array([[1., 20., 200000.], [2., 30., 300000.]])
        if invalid:
            tau[0, 0] = np.nan
        np.savez(job/name, tau_by_trajectory=tau, window_start=262144, window_stop=524288)
        matched = dict(arrays_file=name)
        receipt(job, name, dict(matched_spectrum=matched))
        save_json(development/"lyapunov.json.gz", [dict(candidate_id="c0", seed=7, status="measured",
            diagnostic_job="jobs/lyapunov/c0_s7/origin_float32", matched_spectrum=matched,
            origin_model_sha256="same-model", model_sha256="same-model")])
    exchange_rows = [dict(control_id="c0", seed=7, beta=.3, stability_canonical=.25)]
    return bundle, exchange_rows, dict(navigation_development=development)


class RetentionSourceTests(unittest.TestCase):
    def test_finite_horizon_cannot_calibrate_without_pooled_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, exchange, archives = fixture(Path(temporary))
            bundle["networks"][0]["record"].pop("reach_endpoint_contract")
            with self.assertRaisesRegex(ValueError, "declared pooled-readout contract"):
                load_retention_sources(bundle, exchange, archives)

    def test_nested_budget_rows_use_the_exact_scored_spectrum_and_remain_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, exchange, archives = fixture(root)
            optional = root/"exchange"
            job = optional/"measurements/c0_s7"
            job.mkdir(parents=True)
            np.savez(job/"matched_spectrum.npz", tau_by_stream=[[4., 8., 100.]], scored_steps=1000, warmup_steps=300)
            matched = dict(rates_artifact="matched_spectrum.npz")
            raw = dict(candidate_id="c0", seed=7, status="complete", contract=EXCHANGE_CONTRACT,
                       model_sha256_before="same-model", model_sha256_after="same-model", matched_spectrum=matched,
                       recipe=dict(ridge=.0001, fitting_blocks=3, threshold=.5, intercept_penalized=False,
                                   total_fitting_samples=[12288, 49152]))
            receipt(job, "matched_spectrum.npz", raw)
            plan = dict(contract=EXCHANGE_CONTRACT, profile="full", planned_origins=[dict(candidate_id="c0", seed=7)],
                        settings=dict(readout=dict(total_fitting_samples=[12288, 49152])))
            precision = dict(descriptive_log_tau_interpolation=200., mean_horizon=dict(lower=100., upper=300., status="interval"))
            summary = dict(candidate_id="c0", seed=7, status="complete", matched_spectrum=matched,
                           budgets=[dict(total_fitting_samples=n, precision=precision) for n in [12288, 49152]])
            save_json(optional/"plan.json.gz", plan)
            save_json(optional/"results.json.gz", [raw])
            save_json(optional/"navigation_exchange_analysis.json.gz", dict(contract=EXCHANGE_CONTRACT, records=[summary]))
            paths=[optional/name for name in ["plan.json.gz", "results.json.gz", "navigation_exchange_analysis.json.gz"]]
            save_json(optional/"navigation_exchange_figure_sources.json.gz", dict(contract=EXCHANGE_CONTRACT,
                sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
            result = load_retention_sources(bundle, exchange, archives, optional)
            self.assertEqual(len(result["records"]), 3)
            added = result["records"][1:]
            self.assertEqual([r["budget"] for r in added], [12288, 49152])
            self.assertTrue(all(r["measurement_set"] == "nested_budget_exchange" for r in added))
            self.assertEqual(added[0]["source_role"], "readout_matched_window")
            np.testing.assert_array_equal(added[0]["taus"], [4., 8., 100.])
            self.assertEqual(added[0]["scored_steps"], 1000)

    def test_long_drive_keeps_full_population_and_declares_different_input_window(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, exchange, archives = fixture(Path(temporary))
            result = load_retention_sources(bundle, exchange, archives)
            row = result["records"][0]
            self.assertEqual(row["status"], "complete")
            self.assertEqual(row["measurement_set"], "navigation_bank")
            self.assertEqual(row["source_role"], "origin_lyapunov_late_window")
            self.assertIn("not the readout's exact input window", row["spectrum_scope"])
            np.testing.assert_array_equal(row["taus"], [1., 20., 200000., 2., 30., 300000.])
            self.assertEqual((row["trajectory_count"], row["neuron_count"]), (2, 3))
            self.assertIsNone(row["uncertainty_upper"])
            self.assertEqual(row["budget"], 49152)

    def test_reset_fallback_is_explicit_and_hash_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, exchange, archives = fixture(Path(temporary), long_drive=False)
            row = load_retention_sources(bundle, exchange, archives)["records"][0]
            self.assertEqual(row["source_role"], "reset_spectrum_fallback")
            bundle["networks"][0]["record"]["origin_model_sha256"] = "different-model"
            with self.assertRaisesRegex(ValueError, "different frozen-model"):
                load_retention_sources(bundle, exchange, archives)

    def test_invalid_full_spectrum_retains_the_planned_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, exchange, archives = fixture(Path(temporary), invalid=True)
            result = load_retention_sources(bundle, exchange, archives)
            self.assertEqual(len(result["records"]), 1)
            self.assertEqual(result["records"][0]["status"], "invalid_full_spectrum")
            self.assertIsNone(result["records"][0]["taus"])

    def test_modified_spectrum_does_not_pass_receipt_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, exchange, archives = fixture(Path(temporary))
            path = archives["navigation_development"]/"jobs/lyapunov/c0_s7/origin_float32/matched_spectrum_000524288.npz"
            np.savez(path, tau_by_trajectory=[[2., 3.]])
            with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                load_retention_sources(bundle, exchange, archives)

    def test_readout_and_long_drive_fingerprint_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, exchange, archives = fixture(Path(temporary))
            bundle["networks"][0]["record"]["origin_model_sha256"] = "different-model"
            with self.assertRaisesRegex(ValueError, "different frozen-model"):
                load_retention_sources(bundle, exchange, archives)

    def test_missing_optional_archive_is_reported_without_dropping_bank(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle, exchange, archives = fixture(Path(temporary))
            result = load_retention_sources(bundle, exchange, archives, Path(temporary)/"absent")
            self.assertEqual(len(result["records"]), 1)
            self.assertEqual(result["metadata"]["nested_budget_archive"]["status"], "unavailable")

    def test_nested_budget_archive_must_match_profile_and_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, exchange, archives = fixture(root)
            optional = root/"exchange"
            save_json(optional/"plan.json.gz", dict(contract=EXCHANGE_CONTRACT, profile="smoke"))
            with self.assertRaisesRegex(ValueError, "smoke and full"):
                load_retention_sources(bundle, exchange, archives, optional)
            save_json(optional/"plan.json.gz", dict(contract="old_mean_of_fit_scores", profile="full"))
            with self.assertRaisesRegex(ValueError, "current pooled"):
                load_retention_sources(bundle, exchange, archives, optional)


if __name__ == "__main__":
    unittest.main()
