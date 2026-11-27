"""Saved-data readers verify evidence without importing a learner or resuming it."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from rstlib.core import navigation_artifacts as archives
from rstlib.core import navigation_storage as storage


class ArchiveReaderTests(unittest.TestCase):
    def fixture(self, root):
        parent, reach = root / "development", root / "reach"
        cfg = dict(profile="smoke", shared=dict(kernel_taus=[3., 6., 12.],
            kernel_train_samples=64, kernel_history_steps=512, input_dim=1,
            kernel_warmup_times=10., task_design=dict(burnin_input_steps=30)),
            navigation=dict(stage="development"))
        original = dict(candidate_id="k000_e000", seed=17, kappa_act=.00125,
                        eta_G=.003, origin_model_sha256=None)
        sources = {"archived_learner.py": "a" * 64}
        manifest = dict(stage="development", status="complete", networks=[original],
            planned_seeds=[17], source_hashes=sources,
            bank_records_sha256=archives._digest([original]),
            scientific_config_sha256=archives._digest(archives.scientific_config(cfg)))
        for name, value in (("resolved_config", cfg), ("network_manifest", manifest),
                            ("bank_records", [original]), ("source_hashes", sources)):
            storage.atomic_write_json_gz(parent / f"{name}.json.gz", value)
        recipe = archives.settings("smoke", cfg["shared"])
        plan = dict(profile="smoke", contract=archives.CONTRACT, recipe=recipe,
            amendment=storage.read_json(archives.DECLARATION), planned_origins=[original],
            parent_records_sha256=archives._digest([original]))
        identity = dict(plan=plan, sources=sources,
            parent_manifest_sha256=storage._sha_file(parent / "network_manifest.json.gz"))
        result = dict(status="unavailable_parent_origin", seed=17,
                      recipe=recipe, contract=archives.CONTRACT)
        row = dict(result, candidate_id=original["candidate_id"],
                   kappa_act=original["kappa_act"], eta_G=original["eta_G"], elapsed_seconds=0.)
        job_identity = dict(reach=identity, candidate_id=original["candidate_id"],
                            seed=17, model_sha256=None)
        state = dict(result=result)
        import hashlib
        receipt = dict(state=state,
            identity_sha256=hashlib.sha256(storage._canonical(job_identity)).hexdigest(),
            state_sha256=hashlib.sha256(storage._canonical(state)).hexdigest())
        summary = dict(status="complete", contract=archives.CONTRACT, planned_origins=1,
                       plan_sha256=archives._digest(plan), results_sha256=archives._digest([row]))
        for name, value in (("reach_identity", identity), ("plan", plan),
                            ("summary", summary), ("results", [row])):
            storage.atomic_write_json_gz(reach / f"{name}.json.gz", value)
        storage.atomic_write_json_gz(reach / "measurements/k000_e000_s17/terminal.json.gz", receipt)
        return parent, reach

    def test_historical_sources_and_unknown_planned_origins_remain_readable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent, reach = self.fixture(root)
            before = {p: p.read_bytes() for p in root.rglob("*.gz")}
            records, provenance, _, _ = archives.load_endpoint(parent, reach, "smoke")
            self.assertEqual(len(records), 1)
            self.assertFalse(records[0]["kernel_numerical_resolved"])
            self.assertEqual(provenance["source_review"]["status"], "verified_archive")
            self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*.gz")})

    def test_changed_parent_data_is_not_hidden_by_read_only_import(self):
        with tempfile.TemporaryDirectory() as temp:
            parent, reach = self.fixture(Path(temp))
            rows = storage.read_json(parent / "bank_records.json.gz")
            rows[0]["seed"] += 1
            storage.atomic_write_json_gz(parent / "bank_records.json.gz", rows)
            with self.assertRaisesRegex(storage.CheckpointIntegrityError, "checksum"):
                archives.load_endpoint(parent, reach, "smoke")

    def test_terminal_corruption_and_missing_origins_are_rejected(self):
        for mutation in ("receipt", "denominator"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                parent, reach = self.fixture(Path(temp))
                if mutation == "receipt":
                    path = reach / "measurements/k000_e000_s17/terminal.json.gz"
                    receipt = storage.read_json(path)
                    receipt["state"]["result"]["seed"] += 1
                    storage.atomic_write_json_gz(path, receipt)
                else:
                    storage.atomic_write_json_gz(reach / "results.json.gz", [])
                    summary = storage.read_json(reach / "summary.json.gz")
                    summary["results_sha256"] = archives._digest([])
                    storage.atomic_write_json_gz(reach / "summary.json.gz", summary)
                with self.assertRaises(storage.CheckpointIntegrityError):
                    archives.load_endpoint(parent, reach, "smoke")

    def test_scientific_identity_excludes_resume_but_keeps_the_instrument(self):
        cfg = dict(profile="full", shared=dict(kernel_ridge=.0001, budget={}),
                   navigation=dict(stage="development", resume=False, probe_log_step=.08))
        same = deepcopy(cfg)
        same["navigation"].update(stage="validation", resume=True)
        self.assertEqual(archives.scientific_config(cfg), archives.scientific_config(same))
        same["shared"]["kernel_ridge"] = .001
        self.assertNotEqual(archives.scientific_config(cfg), archives.scientific_config(same))


if __name__ == "__main__":
    unittest.main()
