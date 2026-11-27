"""Prospective followup admission, endpoint separation and paired reporting."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rstlib.core import navigation_storage as storage
from rstlib.core import rnn_navigation as core
from rstlib.experiments import navigation_followup_import as importer
from rstlib.experiments import rnn_navigation as runtime
from rstlib.experiments import rnn_navigation_fiber as fiber
from rstlib.experiments import rnn_navigation_precision as precision
from rstlib.profiles import load_profile
from tests import test_navigation_pareto_selection as fiber_fixtures
from tests import test_rnn_navigation as navigation_fixtures


DECLARATION = dict(id=core.FIBER_CATEGORICAL_CONTRACT, reviewed=True)


class CategoricalFiberTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fiber_fixtures.ParetoSelectionTests()
        self.fixture.setUp()

    def freeze(self, declaration=DECLARATION):
        f = self.fixture
        return core.freeze_navigation(f.records, f.candidates, f.requirements, f.seeds, f.validation,
            f.cfg, reviewed=True, power_review=f.power, fiber_secondary=declaration)

    def comparison(self, frozen, records):
        return next(row for row in core.evaluate_navigation(frozen, records)["fiber_validation"]["comparisons"]
                    if row["requirement_id"] == "middle")

    def test_same_prefix_attainment_does_not_erase_a_resolved_score_cost(self):
        records = self.fixture.validation_records()
        for row in records:
            if row["candidate_id"] == self.fixture.realization:
                for point in row["reach_prefix"]["scores"]:
                    point["mean"] -= .025
                    point["simultaneous_interval"] = [x-.025 for x in point["simultaneous_interval"]]
        result = self.comparison(self.freeze(), records)
        self.assertFalse(result["paired_secondary_supported"])
        categorical = result["categorical_secondary"]
        self.assertEqual(categorical["both_prefix_attainment"]["attained"], 24)
        self.assertTrue(categorical["matched_beta_stability_and_response"])
        self.assertLess(categorical["selected_minus_comparator_score"]["mean_confidence_interval"][1], -.01)
        self.assertIsNone(categorical["automatic_joint_verdict"])
        original = self.comparison(self.freeze(None), records)
        self.assertNotIn("categorical_secondary", original)
        self.assertEqual(original, {k: v for k, v in result.items() if k != "categorical_secondary"})

    def test_unknown_and_common_failures_keep_the_planned_paired_denominator(self):
        records = self.fixture.validation_records()
        selected = [row for row in records if row["candidate_id"] == self.fixture.realization]
        selected[0]["reach_prefix"]["scores"][0]["simultaneous_interval"] = [.49, .51]
        selected[1]["task_score"] = .1
        result = self.comparison(self.freeze(), records)["categorical_secondary"]
        self.assertEqual(result["both_prefix_attainment"]["n_planned"], 24)
        self.assertEqual(result["both_prefix_attainment"]["attained"], 22)
        self.assertEqual(result["both_prefix_attainment"]["not_attained"], 1)
        self.assertEqual(result["both_prefix_attainment"]["unresolved"], 1)

    def test_explicit_named_declaration_and_replay(self):
        for invalid in ({}, dict(DECLARATION, reviewed=False), dict(DECLARATION, maximum_score_loss=.04)):
            with self.assertRaisesRegex(ValueError, "explicit named reviewed"):
                self.freeze(invalid)
        f = self.fixture
        self.assertTrue(core.validate_freeze(self.freeze(), f.records))


class NegativeOverlayTests(unittest.TestCase):
    def setUp(self):
        self.f = navigation_fixtures.NavigationMeasuredPrefixTests()
        self.f.setUp()
        self.f.requirements[2]["minimum_stability"] = .1
        for row in self.f.records:
            if row["candidate_id"] == "k001_e002":
                row["reach_prefix"]["scores"][-1].update(mean=.45, simultaneous_interval=[.4, .6])
            elif row["candidate_id"] == "k002_e002":
                row["reach_prefix"]["scores"][-1].update(mean=.48, simultaneous_interval=[.47, .49])

    def freeze(self, negative=None):
        f = self.f
        return core.freeze_navigation(f.records, f.candidates, f.requirements, f.seeds, f.validation,
            f.cfg, reviewed=True, power_review=f.power_review, negative_records=negative)

    def test_precision_resolves_exclusion_without_changing_the_positive_map(self):
        before = deepcopy(self.f.records)
        with self.assertRaisesRegex(ValueError, "known exclusion"):
            self.freeze()
        negative = deepcopy(self.f.records)
        for row in negative:
            if row["candidate_id"] == "k001_e002":
                row["reach_prefix"]["scores"][-1]["simultaneous_interval"] = [.41, .49]
        frozen = self.freeze(negative)
        self.assertEqual(self.f.records, before)
        self.assertEqual(frozen["development"], core.summarize_development(
            before, self.f.candidates, self.f.seeds, self.f.cfg))
        self.assertTrue(core.validate_freeze(frozen, before, negative_records=negative))
        with self.assertRaisesRegex(ValueError, "negative precision records"):
            core.validate_freeze(frozen, before)
        val = [{**deepcopy(row), "seed": seed} for seed in self.f.validation
               for row in before[:len(self.f.candidates)]]
        result = core.evaluate_navigation(frozen, val)
        self.assertEqual(result["negative_class"]["n_planned"], 24)

    def test_overlay_cannot_change_training_or_response_evidence(self):
        negative = deepcopy(self.f.records)
        negative[0]["gain_kappa"] = .9
        with self.assertRaisesRegex(ValueError, "reach fields only"):
            self.freeze(negative)


class FollowupImportTests(unittest.TestCase):
    def test_unconditional_admission_and_separate_precision_bank(self):
        cfg = runtime.resolved_config(load_profile("full"))
        seeds, chart = runtime.phase_seeds(cfg, "development"), runtime.candidate_grid(cfg)
        added = fiber._candidate(cfg)
        records = [dict(candidate_id=c["candidate_id"], seed=s, kappa_act=c["kappa_act"], eta_G=c["eta_G"],
                        horizon={"status": "unresolved"}, marker="original") for c in chart for s in seeds]
        extra = [dict(candidate_id=added["candidate_id"], seed=s, kappa_act=added["kappa_act"],
                      eta_G=added["eta_G"], numerical_resolved=False) for s in seeds]
        measured = [dict(candidate_id="k002_e000", seed=s) for s in seeds]
        provenance = dict(contract="precision", precision_identity_sha256="pinned",
                          negative_requirement=dict(minimum_horizon=31600., minimum_stability=.40))
        before = deepcopy(records)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            storage.atomic_write_json_gz(directory/"plan.json.gz", dict(planned_seeds=seeds, candidates=[added]))
            request = dict(id=importer.CONTRACT, reviewed=True, fiber_directory=str(directory),
                           precision_directory=str(directory), admit_fiber_unconditionally=True,
                           precision_scope="development_negative_only")
            with patch.object(fiber, "load_fiber", return_value=(extra, {}, cfg, {})), \
                 patch.object(precision, "load_precision", return_value=(measured, provenance, cfg, {"planned_seeds": seeds})), \
                 patch.object(importer, "assert_prospective", return_value={"validation_outcomes_used": False}), \
                 patch("rstlib.experiments.navigation_pooled_reach.endpoint", return_value={"horizon": {"status": "exact", "lower": 3000, "upper": 3000}}):
                positive, augmented, negative, metadata = importer.load_followups(
                    directory, directory, records, chart, "full", request)
                self.assertEqual(len(augmented), 22)
                self.assertEqual(len(positive), 220)
                self.assertEqual(positive[-10:], extra)  # unavailable additions are not discarded
                self.assertEqual(records, before)
                self.assertEqual(positive[:210], before)
                original_narrow = next(r for r in positive if r["candidate_id"] == "k002_e000")
                precise_narrow = next(r for r in negative if r["candidate_id"] == "k002_e000")
                self.assertNotEqual(original_narrow["horizon"], precise_narrow["horizon"])
                self.assertEqual(importer.augmented_candidates(chart, cfg, metadata), augmented)
                with patch.object(fiber, "load_fiber", return_value=(extra[:-1], {}, cfg, {})):
                    with self.assertRaisesRegex(storage.CheckpointIntegrityError, "planned origin"):
                        importer.load_followups(directory, directory, records, chart, "full", request)
            request["admit_fiber_unconditionally"] = False
            with self.assertRaisesRegex(ValueError, "unconditional"):
                importer.reviewed_request(request)

    def test_validation_budget_uses_all_twenty_two_origins(self):
        cfg = runtime.resolved_config(load_profile("full"))
        budget = runtime.planned_budget(cfg, 16, candidate_count=22)
        self.assertEqual(budget["n_candidates"], 22)
        self.assertEqual(budget["by_stage"]["validation"], 24*(22*1864+16*4000))
        self.assertEqual(budget["optimizer_updates_per_additional_validation_seed"], 22*1864+16*4000)


class ReferenceVariancePortabilityTests(unittest.TestCase):
    def config(self):
        raw = load_profile("full")
        raw["navigation"].update(kappa_values=[.5, 1., 2.], eta_values=[.001, .003, .009],
                                 bootstrap_replicates=300, minimum_informative_fibers=0)
        return runtime.resolved_config(raw)

    def test_only_analytic_rounding_is_pinned(self):
        cfg = self.config()
        archived = deepcopy(cfg)
        values = archived["shared"]["task_design"]["reference_variances"]
        values[0] = math.nextafter(values[0], math.inf)
        review = runtime._pin_reference_variances(cfg, archived)
        self.assertTrue(review["rounding_adjusted"])
        self.assertEqual(cfg["shared"]["task_design"]["reference_variances"], values)
        changed = deepcopy(archived)
        changed["shared"]["task_design"]["burnin_input_steps"] += 1
        with self.assertRaisesRegex(ValueError, "task design differs"):
            runtime._pin_reference_variances(cfg, changed)
        changed = deepcopy(archived)
        changed["shared"]["task_design"]["reference_variances"][0] *= 1.00001
        with self.assertRaisesRegex(ValueError, "four-ULP"):
            runtime._pin_reference_variances(cfg, changed)

    def test_validation_uses_frozen_constants_but_rejects_changed_recipe(self):
        cfg = self.config()
        fixture = navigation_fixtures.NavigationContractTests()
        fixture.setUp()
        archived = deepcopy(cfg)
        values = archived["shared"]["task_design"]["reference_variances"]
        values[0] = math.nextafter(values[0], math.inf)
        seeds = runtime.phase_seeds(cfg, "development")
        val = runtime.phase_seeds(cfg, "validation")
        records = [dict(row, seed=seeds[row["seed"]]) for row in fixture.records]
        inference = {key: cfg["navigation"][key] for key in core.navigation_config()}
        frozen = core.freeze_navigation(records, runtime.candidate_grid(cfg), fixture.requirements,
            seeds, val, inference, reviewed=True, power_review=fixture.power_review)
        science = runtime.scientific_config(archived)
        payload = dict(contract=runtime.CONTRACT, scientific_config=science,
            scientific_config_sha256=runtime._digest(science), source_hashes=runtime.source_hashes(),
            validation_seeds=val, frozen=frozen,
            frozen_budget=runtime.planned_budget(cfg, len(core.validation_response_candidates(frozen))))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"freeze.json.gz"
            envelope = dict(payload=payload, sha256=runtime._digest(payload))
            storage.atomic_write_json_gz(path, envelope)
            self.assertEqual(runtime.validated_freeze(path, cfg), envelope)
            self.assertEqual(cfg["shared"]["task_design"]["reference_variances"], values)
            changed = deepcopy(cfg)
            changed["shared"]["kernel_ridge"] *= 2
            with self.assertRaisesRegex(ValueError, "validation settings differ"):
                runtime.validated_freeze(path, changed)


if __name__ == "__main__":
    unittest.main()
