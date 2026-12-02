"""Frozen-budget reach extension, provenance and terminal-only recovery."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rstlib.core import navigation_storage as storage
from rstlib.experiments import rnn_navigation as nav
from rstlib.experiments import rnn_navigation_reach_extension as runner
from rstlib.analysis import navigation_reach_extension as analysis
from rstlib.profiles import load_profile


ROOT = Path(__file__).resolve().parents[1]


class ReachExtensionTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((ROOT/'protocols/exp3/reach_calibration.json').read_text())
        self.cfg = nav.resolved_config(load_profile('full'))

    def test_extended_targets_keep_fixed_budget_input_law_and_ridge(self):
        configured = runner.configured_protocol(self.protocol, 'full', self.cfg['shared'])
        r = configured['readout']
        self.assertEqual(r['total_fitting_samples'], [49152])
        self.assertEqual(configured['primary_total_fitting_samples'], 49152)
        self.assertEqual(r['rng_namespace'], 79700000)
        self.assertEqual(r['ridge'], .0001)
        self.assertEqual(r['warmup_steps'], 400000)
        self.assertEqual(r['history_steps'], 1000000)
        self.assertEqual(r['test_samples'], 800000)
        origins = len(self.protocol['selection']['candidate_ids']) * self.protocol['selection']['seed_count']
        self.assertEqual(runner.forward_budget(r, origins)['optimizer_updates'], 0)
        validation = copy.deepcopy(self.protocol); validation['phase'] = 'validation'
        with self.assertRaises(ValueError):
            runner.configured_protocol(validation, 'full', self.cfg['shared'])
        for field, value in [('ridge', .01), ('total_fitting_samples', 98304), ('test_samples', 10), ('history_times', 2), ('taus', [30, 100000])]:
            bad = copy.deepcopy(self.protocol)
            bad['readout'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.configured_protocol(bad, 'full', self.cfg['shared'])

    def test_declared_coverage_pairs_registered_path_and_boundary_under_one_instrument(self):
        validation_path = ROOT/'protocols/exp3/reach_validation.json'
        validation = json.loads(validation_path.read_text())
        # Both ends of P1->P2 and P2->P3 must be measured with the extended
        # instrument, together with boundary coverage and censored development
        # cases at k001_e001 and k002_e003 that test the extended target range.
        expected = ['k002_e000', 'k002_e001', 'k002_e002', 'k001_e000',
                    'k001_e001', 'k002_e003']
        self.assertEqual(self.protocol['selection']['candidate_ids'], expected)
        self.assertEqual(validation['selection']['candidate_ids'], expected)
        self.assertEqual(self.protocol['selection']['seed_count'], 3)
        self.assertIsNone(validation['selection']['seed_count'])
        calibrated = runner.configured_protocol(self.protocol, 'full', self.cfg['shared'])
        held_out = runner.configured_protocol(validation, 'full', self.cfg['shared'])
        self.assertEqual(calibrated['readout'], held_out['readout'])
        # A reviewed calibration still has to be supplied; matching coverage
        # alone cannot make the confirmation template executable.
        with tempfile.TemporaryDirectory() as temp:
            isolated = Path(temp)/"protocols"/"exp3"/validation_path.name
            isolated.parent.mkdir(parents=True)
            isolated.write_bytes(validation_path.read_bytes())
            with self.assertRaisesRegex(storage.CheckpointIntegrityError, "calibration evidence missing"):
                runner.calibration_evidence(validation, held_out, isolated)

    def test_plan_only_retains_failures_and_never_restores_models(self):
        ids = self.protocol['selection']['candidate_ids']
        rows = [dict(candidate_id=c, seed=s, kappa_act=.005, eta_G=.003,
                     origin_model_sha256=None, status='numerical_failure') for c in ids for s in range(10)]
        manifest = dict(stage='development', planned_seeds=list(range(10)), networks=copy.deepcopy(rows))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'parent'; output = root/'output'; protocol = root/'protocol.json'
            protocol.write_text(json.dumps(self.protocol))
            storage.atomic_write_json_gz(source/'network_manifest.json.gz', manifest)
            for row in rows:
                payload = dict(records=[row], network=row, identity={k: manifest.get(k) for k in
                    ('contract', 'scientific_config_sha256', 'source_hashes', 'stage', 'planned_seeds', 'frozen_sha256', 'device')})
                storage.atomic_write_json_gz(source/'checkpoints/terminal'/f"{row['candidate_id']}_s{row['seed']}.json.gz",
                    dict(payload=payload, sha256=nav._digest(payload)))
            with patch.object(runner, 'verify_parent', return_value=(self.cfg, manifest, rows, {})), \
                 patch.object(runner.nav.shared, '_torch', side_effect=AssertionError('model in plan')):
                plan = runner.run(source, output, 'full', protocol=protocol, plan_only=True)
            self.assertEqual(len(plan['planned_origins']),
                             len(ids) * self.protocol['selection']['seed_count'])
            self.assertEqual({r['seed'] for r in plan['planned_origins']}, {0, 5, 9})
            self.assertTrue(all(r['origin_model_sha256'] is None for r in plan['planned_origins']))
            self.assertFalse(output.exists())
            self.assertEqual(plan['optimizer_updates'], 0)
            for path in (source, source/'child', root):
                with self.assertRaises(ValueError):
                    runner.prepare(source, path, 'full', protocol)

    def test_validation_requires_actual_matching_completed_calibration(self):
        configured = runner.configured_protocol(self.protocol, 'full', self.cfg['shared'])
        validation = copy.deepcopy(self.protocol); validation['phase'] = 'validation'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); protocol = root/'protocol.json'; summary_path = root/'summary.json.gz'
            with self.assertRaises(ValueError):
                runner.calibration_evidence(validation, configured, protocol)
            fields = [dict(candidate_id=c, seed=s, origin_model_sha256='model') for c in self.protocol['selection']['candidate_ids'] for s in (1, 2, 3)]
            plan = dict(contract=runner.CONTRACT, phase='calibration', settings=configured, planned_origins=fields)
            identity = dict(plan=plan)
            rows = []
            for f in fields:
                result = dict(status='complete', recipe=configured['readout'],
                    model_sha256_before='model', model_sha256_after='model', seed=f['seed'])
                state = dict(result=result)
                storage.atomic_write_json_gz(root/'measurements'/f"{f['candidate_id']}_s{f['seed']}"/'terminal.json.gz', dict(
                    identity_sha256=nav._digest(dict(reach_extension=identity, **f)),
                    state_sha256=nav._digest(state), state=state))
                rows.append(dict(result, **f))
            summary = dict(contract=runner.CONTRACT, status='complete', plan_sha256=nav._digest(plan),
                identity_sha256=nav._digest(identity), results_sha256=nav._digest(rows), planned_origins=len(fields))
            for name, value in [('plan', plan), ('summary', summary), ('reach_extension_identity', identity), ('results', rows)]:
                storage.atomic_write_json_gz(root/(name+'.json.gz'), value)
            validation['calibration_evidence'] = dict(summary='summary.json.gz', sha256=storage._sha_file(summary_path))
            evidence = runner.calibration_evidence(validation, configured, protocol)
            self.assertEqual(evidence['sha256'], storage._sha_file(summary_path))
            unrelated = root/'unrelated.json.gz'; unrelated.write_bytes(summary_path.read_bytes())
            validation['calibration_evidence']['summary'] = str(unrelated)
            with self.assertRaises(storage.CheckpointIntegrityError):
                runner.calibration_evidence(validation, configured, protocol)
            validation['calibration_evidence']['summary'] = 'summary.json.gz'
            altered = copy.deepcopy(configured); altered['readout']['test_samples'] *= 2
            with self.assertRaises(storage.CheckpointIntegrityError):
                runner.calibration_evidence(validation, altered, protocol)
            for ids in (configured['selection']['candidate_ids'][:-1],
                        list(reversed(configured['selection']['candidate_ids']))):
                altered = copy.deepcopy(configured)
                altered['selection']['candidate_ids'] = ids
                with self.subTest(candidate_ids=ids), self.assertRaises(storage.CheckpointIntegrityError):
                    runner.calibration_evidence(validation, altered, protocol)
            storage.atomic_write_json_gz(root/'results.json.gz', [])
            summary['results_sha256'] = nav._digest([])
            storage.atomic_write_json_gz(summary_path, summary)
            validation['calibration_evidence']['sha256'] = storage._sha_file(summary_path)
            with self.assertRaises(storage.CheckpointIntegrityError):
                runner.calibration_evidence(validation, configured, protocol)
            validation['calibration_evidence']['sha256'] = '0'*64
            with self.assertRaises(storage.CheckpointIntegrityError):
                runner.calibration_evidence(validation, configured, protocol)

    def test_small_real_probe_restores_no_optimizer_and_terminal_resume_needs_no_model(self):
        from tests.test_navigation_readout_comparison import state
        from tests.test_navigation_exchange import recipe, config
        torch = nav.shared._torch(); threads = torch.get_num_threads(); torch.set_num_threads(1)
        try:
            raw = recipe(); raw['samples_per_block'] = [16]
            r = runner.validate_recipe(raw)
            fingerprint = nav.model_fingerprint(state()['model'])
            fields = [dict(candidate_id=c, seed=s, kappa_act=.005, eta_G=.003, origin_model_sha256=fingerprint)
                      for c in ('a', 'b') for s in (123, 124)]
            configured = dict(readout=r, selection=dict(candidate_ids=['a', 'b'], seed_count=2), primary_total_fitting_samples=48)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); source = root/'parent'; out = root/'output'
                storage.atomic_write_json_gz(source/'network_manifest.json.gz', {'fixture': 1})
                original = (source/'network_manifest.json.gz').read_bytes()
                plan = dict(contract=runner.CONTRACT, phase='calibration', settings=configured,
                    planned_origins=fields, spectral_support=config(), source=str(source))
                with patch.object(runner, 'prepare', return_value=(plan, {'shared': config()}, {}, fields)), \
                     patch.object(runner, 'origin_payload', return_value=({}, {})), \
                     patch.object(runner, 'restore_model', side_effect=lambda *args: state()['model']):
                    with self.assertRaises(storage.IdentityMismatch):
                        runner.run(source, root/'missing', 'smoke', protocol=root/'unused.json', resume=True)
                    self.assertFalse((root/'missing').exists())
                    result = runner.run(source, out, 'smoke', protocol=root/'unused.json')
                    self.assertEqual(result['optimizer_updates'], 0)
                    with patch.object(runner, 'restore_model', side_effect=AssertionError('terminal restore')):
                        resumed = runner.run(source, out, 'smoke', protocol=root/'unused.json', resume=True)
                    self.assertEqual(result['results_sha256'], resumed['results_sha256'])
                values = analysis.load(out)
                self.assertEqual(len(values['results']), 4)
                products = analysis.analyze(out, dpi=400)
                self.assertTrue(all(p.exists() for p in products))
                self.assertEqual(analysis.analyze(out, dpi=400), products)
                marker = out/'analysis/reach_extension_figure_sources.json.gz'
                owned = storage.read_json(marker); modified = dict(owned, source=str(root/'other'))
                storage.atomic_write_json_gz(marker, modified)
                with self.assertRaises(ValueError):
                    analysis.analyze(out, dpi=400)
                storage.atomic_write_json_gz(marker, owned)
                for bad_output in (source/'analysis', source, out, out/'measurements'):
                    with self.subTest(output=bad_output), self.assertRaises(ValueError):
                        analysis.analyze(out, bad_output, dpi=400)
                self.assertEqual((source/'network_manifest.json.gz').read_bytes(), original)
                # Re-signing the aggregate cannot bypass terminal measurement receipts.
                rows = values['results']; rows[0]['evaluations'][0]['scores'][0][0] += .1
                storage.atomic_write_json_gz(out/'results.json.gz', rows)
                summary = storage.read_json(out/'summary.json.gz'); summary['results_sha256'] = nav._digest(rows)
                storage.atomic_write_json_gz(out/'summary.json.gz', summary)
                with self.assertRaises(storage.CheckpointIntegrityError):
                    analysis.load(out)
        finally:
            torch.set_num_threads(threads)


if __name__ == '__main__':
    unittest.main()
