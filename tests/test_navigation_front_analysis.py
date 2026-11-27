"""Saved-data front imports preserve frozen choices, case coverage and receipts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from rstlib.analysis import plot_navigation_front as front
from rstlib.core import navigation_artifacts as archives
from rstlib.core import navigation_storage as storage
from rstlib.core import rnn_navigation as nav
from rstlib.core.navigation_observations import CONTRACT, endpoint


def write(directory, name, value):
    storage.atomic_write_json_gz(directory / (name + ".json.gz"), value)


def validation_archive(root, frozen):
    directory = root / "exp2_validation_smoke" / "rnn"
    directory.mkdir(parents=True)
    cfg = dict(profile="smoke", shared=dict(tau_min=10., tau_max=120000.),
               navigation=dict(stage="validation"))
    sources = {"archived_training.py": "archived-hash-not-current-source"}
    scientific = archives.scientific_config(cfg)
    recipe = dict(contract=CONTRACT, taus=[3., 6., 12.], test_replicates=3,
        threshold=.5, primary_tau=6., alpha=.05, total_fitting_samples=768,
        samples_per_block=256)
    reach = dict(contract=CONTRACT, recipe=recipe)
    payload = dict(frozen=frozen, scientific_config=scientific,
        scientific_config_sha256=nav.content_hash(scientific), source_hashes=sources,
        validation_seeds=frozen["validation_seeds"], reach_endpoint=reach)
    envelope = dict(payload=payload, sha256=nav.content_hash(payload))
    identity = dict(stage="validation", source_hashes=sources,
        scientific_config_sha256=nav.content_hash(scientific),
        frozen_sha256=envelope["sha256"], planned_seeds=frozen["validation_seeds"])
    records, networks = [], []
    for c in frozen["candidates"]:
        for seed in frozen["validation_seeds"]:
            network = dict(candidate_id=c["candidate_id"], seed=seed, status="complete",
                           kappa_act=c["kappa_act"], eta_G=c["eta_G"])
            measured = dict(contract=CONTRACT, status="complete", recipe=recipe, seed=seed,
                model_sha256_before="model", model_sha256_after="model", training_scores=[.9, .8, .7],
                evaluations=[dict(stream=i, scores=[.8+i*.001, .6, .4-i*.001]) for i in range(3)])
            row = dict(network, origin_model_sha256="model", origin_numerical_resolved=True,
                       numerical_resolved=True, beta_diagnostic=.4, information_diagnostic=4.,
                       **endpoint(measured))
            records.append(row)
            networks.append(network)
            name = f"{c['candidate_id']}_s{seed}"
            body = dict(identity=identity, network=network, records=[row])
            write(directory / "checkpoints" / "terminal", name,
                  dict(payload=body, sha256=nav.content_hash(body)))
            measurement_identity = dict(contract=CONTRACT, recipe=recipe, network_seed=seed,
                frozen_endpoint=reach, model_sha256="model", source_hashes=sources)
            state = dict(result=measured, _artifacts={})
            write(directory / "measurements" / (name + "_pooled_reach"), "terminal",
                dict(identity_sha256=nav.content_hash(measurement_identity), state=state,
                     state_sha256=nav.content_hash(state)))
    manifest = dict(identity, status="complete", networks=networks,
                    bank_records_sha256=nav.content_hash(records))
    for name, value in dict(resolved_config=cfg, source_hashes=sources, bank_records=records,
            network_manifest=manifest, candidates=frozen["candidates"], frozen_navigation=envelope).items():
        write(directory, name, value)
    return directory, records, manifest


class FrontArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_rnn_navigation import NavigationContractTests
        fixture = NavigationContractTests()
        fixture.setUp()
        cls.frozen = fixture.freeze()

    def test_validation_uses_frozen_development_front_without_reselection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, rows, manifest = validation_archive(root, self.frozen)
            with mock.patch.object(nav, "summarize_development", side_effect=AssertionError("reselection")):
                bundle = front.load_validation(root, "smoke")
            expected = front.summarize_front(self.frozen["development"], self.frozen["candidates"])
            self.assertEqual(bundle["front"]["conservative_front_candidate_ids"],
                             expected["conservative_front_candidate_ids"])
            self.assertEqual(len(bundle["records"]), len(rows))
            self.assertEqual(bundle["seeds"], self.frozen["validation_seeds"])
            # Updating both aggregate hashes cannot bypass the committed case receipt.
            rows[0]["information_diagnostic"] = 123.
            manifest["bank_records_sha256"] = nav.content_hash(rows)
            write(directory, "bank_records", rows)
            write(directory, "network_manifest", manifest)
            with self.assertRaisesRegex(storage.CheckpointIntegrityError, "terminal case"):
                front.load_validation(root, "smoke")

    def test_validation_folder_rename_preserves_frozen_front_and_receipt_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, _, _ = validation_archive(root, self.frozen)
            before = {str(path.relative_to(directory)): path.read_bytes()
                      for path in directory.rglob("*") if path.is_file()}
            legacy_bundle = front.load_validation(root, "smoke")
            canonical = root / "exp3_navigation_validation_smoke" / "rnn"
            directory.parent.rename(canonical.parent)
            relocated_bundle = front.load_validation(root, "smoke")
            self.assertEqual(relocated_bundle["front"], legacy_bundle["front"])
            self.assertEqual(relocated_bundle["records"], legacy_bundle["records"])
            self.assertEqual(before, {str(path.relative_to(canonical)): path.read_bytes()
                                     for path in canonical.rglob("*") if path.is_file()})

    def test_incomplete_and_missing_validation_are_not_silently_analyzed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                front.load_validation(root, "smoke")
            directory, rows, manifest = validation_archive(root, self.frozen)
            manifest["status"] = "running"
            write(directory, "network_manifest", manifest)
            with self.assertRaisesRegex(ValueError, "completed"):
                front.load_validation(root, "smoke")
            manifest["status"] = "complete"
            manifest["networks"].pop()
            rows.pop()
            manifest["bank_records_sha256"] = nav.content_hash(rows)
            write(directory, "network_manifest", manifest)
            write(directory, "bank_records", rows)
            with self.assertRaisesRegex(storage.CheckpointIntegrityError, "every planned"):
                front.load_validation(root, "smoke")

    def test_case_grid_retains_failures_but_rejects_changed_controls(self):
        chart = [dict(candidate_id="a", kappa_act=.01, eta_G=.02)]
        rows = [dict(chart[0], seed=s, status="numerical_failure") for s in (1, 2)]
        front._complete_grid(rows, chart, [1, 2])
        rows[0]["eta_G"] = .03
        with self.assertRaisesRegex(storage.CheckpointIntegrityError, "coordinates"):
            front._complete_grid(rows, chart, [1, 2])

    def test_failed_reach_requires_receipt_but_preprobe_training_failure_does_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, rows, manifest = validation_archive(root, self.frozen)
            row, network = rows[0], manifest["networks"][0]
            name = f"{row['candidate_id']}_s{row['seed']}"
            case_path = directory / "checkpoints" / "terminal" / (name + ".json.gz")
            case = storage.read_json(case_path)
            probe_path = directory / "measurements" / (name + "_pooled_reach") / "terminal.json.gz"
            probe = storage.read_json(probe_path)
            measured = probe["state"]["result"]
            measured.update(status="numerical_failure", failure="nonfinite readout errors", no_retry=True)
            for key in archives.REACH_FIELDS:
                row.pop(key, None)
            row.update(endpoint(measured))
            network["kernel_status"] = "numerical_failure"
            network["kernel_failure_receipt"] = str(probe_path.relative_to(directory))

            def commit_case():
                case["payload"].update(network=network, records=[row])
                case["sha256"] = nav.content_hash(case["payload"])
                write(case_path.parent, name, case)
                manifest["bank_records_sha256"] = nav.content_hash(rows)
                write(directory, "bank_records", rows)
                write(directory, "network_manifest", manifest)

            probe["state_sha256"] = nav.content_hash(probe["state"])
            write(probe_path.parent, "terminal", probe)
            commit_case()
            bundle = front.load_validation(root, "smoke")
            self.assertFalse(bundle["records"][0]["kernel_numerical_resolved"])
            probe_path.unlink()
            with self.assertRaisesRegex(storage.CheckpointIntegrityError, "terminal measurement receipt"):
                front.load_validation(root, "smoke")

            # Runtime failures during origin training have no probe status or
            # receipt; they still remain in the complete planned-case ledger.
            for key in archives.REACH_FIELDS:
                row.pop(key, None)
            for key in ("origin_model_sha256", "origin_numerical_resolved"):
                row.pop(key, None)
            row.update(status="numerical_failure", numerical_resolved=None,
                       beta_diagnostic=None, information_diagnostic=None,
                       horizon=dict(status="unresolved", lower=None, upper=None))
            network.update(status="numerical_failure")
            network.pop("kernel_status")
            network.pop("kernel_failure_receipt")
            commit_case()
            bundle = front.load_validation(root, "smoke")
            self.assertEqual(len(bundle["records"]), len(rows))
            self.assertEqual(bundle["records"][0]["status"], "numerical_failure")

    def test_roundoff_tolerance_preserves_categories_and_structure(self):
        base = dict(score=.5, attained=True, labels=["pass"], n=8)
        near = dict(base, score=.5+1e-13)
        self.assertTrue(front._same_reduction(base, near))
        for changed in (dict(base, score=.501), dict(base, attained=1),
                        dict(base, labels=["unresolved"]), dict(base, extra=0)):
            self.assertFalse(front._same_reduction(base, changed))

    def test_output_is_separate_and_recovery_cannot_mix_cohorts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            with self.assertRaisesRegex(ValueError, "separate"):
                front._output_guard(source / "plots", [source], "development", "full")
            output = front.default_output(root, "development", "full")
            self.assertEqual(output, root / "exp3_navigation_development_full" / "pareto_front")
            output.mkdir(parents=True)
            marker = output / "pareto_front_provenance.json"
            marker.write_text(json.dumps(dict(contract=front.CONTRACT, phase="development", profile="full", status="running")))
            front._output_guard(output, [source], "development", "full")
            with self.assertRaisesRegex(ValueError, "another"):
                front._output_guard(output, [source], "validation", "full")
            self.assertNotEqual(output, front.default_output(root, "development", "smoke"))

    def test_default_front_follows_legacy_import_without_creating_another_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "exp2_validation_full" / "rnn"
            source.mkdir(parents=True)
            output = front.default_output(root, "validation", "full")
            self.assertEqual(output, source.parent / "pareto_front")
            front._output_guard(output, [source], "validation", "full")
            self.assertFalse((root / "exp3_navigation_validation_full").exists())


if __name__ == "__main__":
    unittest.main()
