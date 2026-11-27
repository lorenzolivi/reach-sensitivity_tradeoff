"""Exp2 routing and artifact-only reports; no network is trained."""
import gzip
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from rstlib.core.io_utils import experiment_run_name
from rstlib.core.navigation_storage import read_json, resolve_artifact
from rstlib.profiles import load_profile

ROOT = Path(__file__).resolve().parents[1]


class NavigationRoutingTests(unittest.TestCase):
    def test_stage_paths_follow_paper_numbers_with_legacy_internal_keys(self):
        self.assertEqual(experiment_run_name('exp2', 'full'), 'exp2_full')
        self.assertEqual(experiment_run_name('exp2', 'full', navigation_stage='plan'), 'exp3_navigation_plan_full')
        with self.assertRaises(ValueError):
            experiment_run_name('exp2', 'full', navigation_stage='validation', dataset='electricity')

    def test_full_plan_never_loads_training_and_preserves_prior_outputs(self):
        import run
        from rstlib.experiments import rnn_navigation as runtime
        with tempfile.TemporaryDirectory() as tmp:
            argv = ['run.py', '--experiment', 'exp2', '--modality', 'rnn', '--profile', 'full', '--output-root', tmp]
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(runtime.shared, '_torch', side_effect=AssertionError('training loaded')):
                run.main()
            output = Path(tmp)/'exp3_navigation_plan_full/rnn'
            budget = read_json(output/'planned_budget.json')
            self.assertEqual(budget['maximum_optimizer_updates'], 4186896)
            self.assertEqual(budget['maximum_optimizer_updates_including_pilot'], 4310040)
            self.assertEqual(read_json(output/'summary.json')['optimizer_updates'], 0)
            path = resolve_artifact(output/'planned_budget.json')
            original = path.read_bytes()
            with mock.patch.object(sys, 'argv', argv), self.assertRaisesRegex(ValueError, 'empty output directory'):
                run.main()
            self.assertEqual(path.read_bytes(), original)

    def test_default_shell_plan_is_foreground_and_routes_only_physical_rnn(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {k: v for k, v in os.environ.items() if not k.startswith(('X_', 'R_', 'RST_'))}
            env.update(PYTHON='/bin/echo', RESULTS_DIR=tmp)
            result = subprocess.run(['bash', str(ROOT/'rst.sh'), 'exp2', 'full'], cwd=ROOT,
                                    env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--set navigation.stage=plan', result.stdout)
            self.assertIn('--experiment exp2 --modality rnn', result.stdout)
            self.assertNotIn('--modality theory', result.stdout)
            self.assertFalse(list(Path(tmp).glob('*.pid')))
            self.assertIn('[exit] status=0', (Path(tmp)/'rst_exp3_navigation_plan_full.log').read_text())
            self.assertFalse(list(Path(tmp).glob('*.log.gz')))

    def test_plain_launch_logs_append_success_and_failure_without_touching_legacy_gzip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root/'fake-python'
            fake.write_text('#!/bin/bash\nprintf "args: %s\\n" "$*"\nprintf "stderr output\\n" >&2\nexit "${FAKE_EXIT:-0}"\n')
            fake.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if not k.startswith(('X_', 'R_', 'RST_'))}
            env.update(PYTHON=str(fake), RESULTS_DIR=tmp, FOREGROUND='1', X_NAV_STAGE='pilot', X_NAV_RESUME='1')
            legacy = root/'rst_exp2_pilot_full.log.gz'
            legacy.write_bytes(gzip.compress(b'previous compressed run\n')[:-5])
            legacy_bytes = legacy.read_bytes()
            log = root/'rst_exp3_navigation_pilot_full.log'
            prior = ''
            for exitcode in (0, 7):
                result = subprocess.run(['bash', str(ROOT/'rst.sh'), 'exp2', 'full'], cwd=ROOT,
                    env={**env, 'FAKE_EXIT': str(exitcode)}, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, exitcode, result.stdout+result.stderr)
                logged = log.read_text()
                self.assertTrue(logged.startswith(prior))
                self.assertIn(f'[exit] status={exitcode}', logged)
                self.assertIn('--resume', logged)
                self.assertIn('navigation.stage=pilot', logged)
                self.assertIn('stderr output', logged)
                prior = logged
            self.assertEqual(logged.count('[start]'), 2)
            self.assertEqual(logged.count('stderr output'), 2)
            self.assertEqual(legacy.read_bytes(), legacy_bytes)
            self.assertFalse(list(root.glob('*.recovery-*')))

    def test_invalid_shell_override_cannot_disappear_in_process_substitution(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {k: v for k, v in os.environ.items() if not k.startswith(('X_', 'R_', 'RST_'))}
            env.update(PYTHON='/bin/echo', RESULTS_DIR=tmp, X_NAV_SET='controlled.num_beta=2')
            result = subprocess.run(['bash', str(ROOT/'rst.sh'), 'exp2', 'full'], cwd=ROOT,
                                    env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn('run.py', result.stdout)

    def test_analysis_launcher_appends_plain_logs_and_preserves_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root/'fake-python'
            fake.write_text('#!/bin/bash\nprintf "plot output\\n"\nprintf "plot stderr\\n" >&2\nexit "${FAKE_EXIT:-0}"\n')
            fake.chmod(0o755)
            legacy = root/'plot_exp2_plan_full.log.gz'
            legacy.write_bytes(gzip.compress(b'previous compressed plot run\n'))
            legacy_bytes = legacy.read_bytes()
            env = {k: v for k, v in os.environ.items() if not k.startswith(('X_', 'R_', 'RST_'))}
            env.update(PYTHON=str(fake), RESULTS_DIR=tmp, X_NAV_STAGE='plan')
            prior = ''
            for status in (0, 7):
                result = subprocess.run(['bash', str(ROOT/'plot_all.sh'), 'exp2', 'full'], cwd=ROOT,
                    env={**env, 'FAKE_EXIT': str(status)}, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, status, result.stdout+result.stderr)
                logged = (root/'plot_exp3_navigation_plan_full.log').read_text()
                self.assertTrue(logged.startswith(prior))
                self.assertIn(f'[exit] status={status}', logged)
                prior = logged
            self.assertEqual(logged.count('[start]'), 2)
            self.assertEqual(logged.count('plot output'), 2)
            self.assertEqual(logged.count('plot stderr'), 2)
            self.assertEqual(legacy.read_bytes(), legacy_bytes)
            self.assertFalse(list(root.glob('*.recovery-*')))

    def test_background_log_is_live_and_stop_terminates_owned_simulation_tree(self):
        def alive(pid):
            try:
                os.kill(pid, 0)
                return True
            except ProcessLookupError:
                return False
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root/'fake-python'
            fake.write_text('#!/bin/bash\nprintf "%s\\n" "$$" > "$FAKE_PARENT"\nsleep 30 &\nprintf "%s\\n" "$!" > "$FAKE_CHILD"\nprintf "live progress before completion\\n"\nprintf "live stderr before completion\\n" >&2\nwait\n')
            fake.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if not k.startswith(('X_', 'R_', 'RST_')) and k != 'FOREGROUND'}
            env.update(PYTHON=str(fake), RESULTS_DIR=tmp, X_NAV_STAGE='pilot',
                FAKE_PARENT=str(root/'parent.pid'), FAKE_CHILD=str(root/'child.pid'))
            result = subprocess.run(['bash', str(ROOT/'rst.sh'), 'exp2', 'full'], cwd=ROOT,
                env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            pidfile = root/'rst_exp3_navigation_pilot_full.pid'
            owned = [int(pidfile.read_text())]
            try:
                deadline = time.monotonic()+8
                while not all((root/f'{kind}.pid').exists() for kind in ('parent', 'child')):
                    if time.monotonic() > deadline:
                        self.fail('fake simulation did not start')
                    time.sleep(.02)
                owned.extend(int((root/f'{kind}.pid').read_text()) for kind in ('parent', 'child'))
                log = root/'rst_exp3_navigation_pilot_full.log'
                while not log.exists() or 'live stderr before completion' not in log.read_text():
                    if time.monotonic() > deadline:
                        self.fail('running simulation output was not visible in the plain log')
                    time.sleep(.02)
                self.assertIn('live progress before completion', log.read_text())
                self.assertNotIn('[exit]', log.read_text())
                self.assertTrue(all(alive(pid) for pid in owned))
                self.assertFalse((root/'rst_exp3_navigation_pilot_full.log.gz').exists())
                os.kill(owned[0], signal.SIGTERM)
                while pidfile.exists() or any(alive(pid) for pid in owned[1:]):
                    if time.monotonic() > deadline:
                        self.fail('launcher stop left its fake simulation running')
                    time.sleep(.02)
                self.assertIn('[stop] status=143', log.read_text())
                self.assertFalse(list(root.glob('.navigation-log.*')))
            finally:
                for pid in owned:
                    if alive(pid):
                        os.kill(pid, signal.SIGKILL)

    def test_plot_plan_is_artifact_only_and_has_source_manifest(self):
        from rstlib.experiments import rnn_navigation as runtime
        from rstlib.analysis.plot_rnn_navigation import plot
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(runtime.shared, '_torch', side_effect=AssertionError('training loaded')):
                runtime.run(load_profile('full'), tmp)
                paths = plot(tmp, dpi=400)
            png = Path(tmp)/'exp3_navigation_budget.png'
            self.assertIn(png, paths)
            self.assertTrue(png.exists())
            report = read_json(Path(tmp)/'navigation_analysis.json')
            self.assertEqual(report['positive_power']['critical_successes'], 17)
            self.assertEqual(report['grid_alternatives'][1]['total_updates'], 4186896)
            five = next(r for r in report['response_subset_scenarios'] if r['probed_candidates'] == 5)
            self.assertEqual(five['total_including_pilot'], 2774040)
            scenario = next(r for r in report['missingness_power_scenarios']
                            if r['planned_seeds'] == 44 and r['unknown_fraction_each_class'] == .2)
            self.assertEqual(scenario['critical_successes_each_class'], 28)
            self.assertGreater(scenario['joint_power_lower_bound'], .8)
            self.assertIn(Path(tmp)/'navigation_power_planning.csv.gz', paths)
            from PIL import Image
            with Image.open(png) as image:
                self.assertGreaterEqual(image.info['dpi'][0], 399.9)

    def test_enlarged_plan_reports_actual_count_power_and_budget(self):
        from rstlib.experiments import rnn_navigation as runtime
        from rstlib.analysis.plot_rnn_navigation import planning_report
        cfg = load_profile('full')
        cfg['navigation']['validation_seeds'] = 44
        cfg = runtime.resolved_config(cfg)
        report = planning_report(cfg, cfg['budget'])
        self.assertEqual(report['positive_power']['planned'], 44)
        self.assertEqual(report['positive_power']['critical_successes'], 28)
        five = next(r for r in report['response_subset_scenarios'] if r['probed_candidates'] == 5)
        self.assertEqual(five['total_including_pilot'], 3956920)

    def test_validation_report_preserves_origin_after_response_failure(self):
        from rstlib.experiments import rnn_navigation as runtime
        from rstlib.analysis.plot_rnn_navigation import plot, _trusted
        from rstlib.core.rnn_navigation import content_hash
        from rstlib.core.navigation_storage import atomic_write_json_gz
        from tests.test_rnn_navigation import NavigationContractTests
        fixture = NavigationContractTests()
        fixture.setUp()
        frozen = fixture.freeze()
        records = fixture.validation_records()
        chosen = next(s['selected_candidate_id'] for s in frozen['selections'] if s['predicted_feasible'])
        row = next(r for r in records if r['candidate_id'] == chosen)
        row.update(numerical_resolved=False, origin_numerical_resolved=True, response_numerical_resolved=False)
        self.assertTrue(_trusted(row))
        cfg = runtime.resolved_config(load_profile('full'))
        cfg['navigation']['stage'] = 'validation'
        payload = dict(frozen=frozen)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            artifacts = dict(resolved_config=cfg, planned_budget=cfg['budget'], bank_records=records,
                candidates=fixture.candidates, frozen_navigation=dict(payload=payload, sha256=content_hash(payload)),
                network_manifest=dict(bank_records_sha256=content_hash(records), networks=records,
                    planned_seeds=fixture.validation, status='complete'))
            for name, value in artifacts.items():
                atomic_write_json_gz(directory/f'{name}.json.gz', value)
            paths = plot(tmp, dpi=400)
            report = read_json(directory/'navigation_analysis.json')
            self.assertTrue(report['primary']['rejected'])
            self.assertTrue(report['validation_bank_gain']['all_positive_selection_gains_verified'])
            gain = next(r for r in report['validation_bank_gain']['candidates'] if r['candidate_id'] == chosen)
            self.assertEqual(gain['n_resolved'], 23)
            self.assertEqual(gain['n_planned'], 24)
            self.assertIn(directory/'exp3_navigation_bank_gain.png', paths)
            self.assertIn(directory/'navigation_development_negative_chart.csv.gz', paths)
            self.assertIn(directory/'navigation_validation_negative_chart.csv.gz', paths)
            self.assertEqual(len(report['full_chart_negative_descriptive']['rows']), len(records))
            evaluation = read_json(directory/'analysis_navigation_evaluation.json')
            self.assertEqual(evaluation['positive_class']['successes'], 24)
            self.assertEqual(evaluation['negative_class']['successes'], 24)


if __name__ == '__main__':
    unittest.main()
