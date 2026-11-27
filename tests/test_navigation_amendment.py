"""An inference amendment imports immutable data without permitting changed training."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rstlib.core import navigation_storage as storage
from rstlib.experiments import navigation_amendment as amendment
from rstlib.experiments import rnn_navigation as runtime
from rstlib.profiles import load_profile


class AmendmentTests(unittest.TestCase):
    def baseline(self):
        return json.loads(amendment.REVIEWED.read_text())["baselines"][0]["source_hashes"]

    def test_exact_reviewed_sources_only_and_primitives_still_pinned(self):
        old, current = self.baseline(), runtime.source_hashes()
        review = amendment.source_review(old, current, purpose="freeze")
        self.assertEqual(review["status"], "reviewed_transition")
        self.assertFalse(review["parent_identity_rewritten"])
        for side in ("old", "new"):
            a, b = dict(old), dict(current)
            (a if side == "old" else b)["rstlib/experiments/emergent.py"] = "altered"
            with self.subTest(side=side), self.assertRaises(storage.IdentityMismatch):
                amendment.source_review(a, b, purpose="freeze")
        pilot = next(row["source_hashes"] for row in json.loads(amendment.REVIEWED.read_text())["baselines"]
                     if row["name"] == "current_single_fit_pilot")
        edited = dict(current)
        edited["rstlib/experiments/rnn_navigation.py"] = "f"*64
        with self.assertRaisesRegex(storage.IdentityMismatch, "target implementation"):
            amendment.source_review(old, edited, purpose="freeze")
        amendment.source_review(pilot, current, purpose="measurement")
        with self.assertRaises(storage.IdentityMismatch):
            amendment.source_review(pilot, current, purpose="freeze")

    def test_only_named_review_and_inference_additions_are_allowed(self):
        cfg = runtime.resolved_config(load_profile("full"))
        old = copy.deepcopy(cfg)
        for key in amendment.AMENDED_SETTINGS:
            old["navigation"].pop(key, None)
        manifest = {"source_hashes": self.baseline()}
        request = dict(id=amendment.AMENDMENT, reviewed=True)
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)/"exp2_development_full/rnn"
            parent.mkdir(parents=True)
            storage.atomic_write_json_gz(parent/"source_hashes.json.gz", self.baseline())
            with self.assertRaisesRegex(ValueError, "reviewed protocol_amendment"):
                amendment.review_freeze(parent, old, cfg, manifest, None)
            review = amendment.review_freeze(parent, old, cfg, manifest, request)
            self.assertFalse(review["validation_outcomes_used"])
            changed = copy.deepcopy(cfg)
            changed["shared"]["kernel_ridge"] *= 2
            with self.assertRaisesRegex(ValueError, "measurement recipe"):
                amendment.review_freeze(parent, old, changed, manifest, request)
            ledger = Path(tmp)/"exp2_validation_full/rnn/network_manifest.json.gz"
            storage.atomic_write_json_gz(ledger, dict(stage="validation", networks=[dict(seed=runtime.phase_seeds(cfg,"validation")[0])]))
            with self.assertRaisesRegex(ValueError, "already have an archive"):
                amendment.review_freeze(parent, old, cfg, manifest, request)

    def test_parent_checks_every_ledger_before_remeasurement(self):
        cfg = runtime.resolved_config(load_profile("smoke"))
        cfg["navigation"]["stage"] = "pilot"
        records = [dict(candidate_id="k000_e000", seed=17)]
        manifest = dict(stage="pilot", status="complete", networks=records,
            source_hashes=self.baseline(), bank_records_sha256=runtime._digest(records),
            scientific_config_sha256=runtime._digest(runtime.scientific_config(cfg)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in (("resolved_config",cfg),("network_manifest",manifest),
                               ("bank_records",records),("source_hashes",self.baseline())):
                storage.atomic_write_json_gz(root/f"{name}.json.gz",data)
            amendment.verify_parent(root,"smoke")
            manifest["networks"] = records*2
            storage.atomic_write_json_gz(root/"network_manifest.json.gz",manifest)
            with self.assertRaisesRegex(storage.CheckpointIntegrityError,"ledger"):
                amendment.verify_parent(root,"smoke")
            manifest["networks"] = records
            storage.atomic_write_json_gz(root/"network_manifest.json.gz",manifest)
            storage.atomic_write_json_gz(root/"bank_records.json.gz",[dict(records[0],seed=18)])
            with self.assertRaisesRegex(storage.CheckpointIntegrityError,"checksum"):
                amendment.verify_parent(root,"smoke")

    def test_reviewed_old_bank_freezes_without_rewriting_parent(self):
        from tests.test_rnn_navigation import NavigationContractTests
        fixture = NavigationContractTests()
        fixture.setUp()
        config = load_profile("full")
        config["navigation"].update(stage="freeze", kappa_values=[.5,1.,2.], eta_values=[.001,.003,.009],
            bootstrap_replicates=300, minimum_informative_fibers=0, reviewed_requirements=True)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); parent=root/"exp2_development_full/rnn"; parent.mkdir(parents=True)
            req=root/"requirements.json"
            req.write_text(json.dumps(dict(requirements=fixture.requirements,power_review=fixture.power_review,
                protocol_amendment=dict(id=amendment.AMENDMENT,reviewed=True))))
            config["navigation"].update(development_dir=str(parent),requirements_file=str(req))
            cfg=runtime.resolved_config(config)
            old=copy.deepcopy(cfg)
            old["navigation"]["stage"]="development"
            # The DGX archive and the analysis host can round this analytic
            # variance one ULP apart; the archived runtime constant wins.
            variances = old["shared"]["task_design"]["reference_variances"]
            variances[0] = math.nextafter(variances[0], math.inf)
            for key in amendment.AMENDED_SETTINGS:
                old["navigation"].pop(key,None)
            seeds=runtime.phase_seeds(cfg,"development")
            records=[dict(row,seed=seeds[row["seed"]]) for row in fixture.records]
            manifest=dict(stage="development",status="complete",source_hashes=self.baseline(),
                scientific_config_sha256=runtime._digest(runtime.scientific_config(old)),
                development_scientific_config_sha256=runtime._digest(runtime.development_scientific_config(old)),
                bank_records_sha256=runtime._digest(records),networks=records)
            for name,data in (("resolved_config",old),("network_manifest",manifest),
                              ("source_hashes",self.baseline()),("bank_records",records)):
                storage.atomic_write_json_gz(parent/f"{name}.json.gz",data)
            before={p.name:p.read_bytes() for p in parent.iterdir()}
            with patch.object(runtime.shared,"_torch",side_effect=AssertionError("freeze loaded training")):
                result=runtime.run(config,root/"freeze")
            self.assertEqual(result["status"],"frozen")
            envelope=runtime.validated_freeze(root/"freeze/frozen_navigation.json.gz",cfg)
            review=envelope["payload"]["protocol_amendment"]
            self.assertEqual(review["original_source_hashes"],self.baseline())
            self.assertFalse(review["parent_identity_rewritten"])
            self.assertTrue(envelope["payload"]["derived_constant_rounding_review"]["rounding_adjusted"])
            self.assertEqual(cfg["shared"]["task_design"]["reference_variances"], variances)
            saved = storage.read_json(root/"freeze/resolved_config.json.gz")
            self.assertEqual(saved["shared"]["task_design"]["reference_variances"], variances)
            self.assertEqual(before,{p.name:p.read_bytes() for p in parent.iterdir()})


if __name__ == "__main__":
    unittest.main()
