"""Dispatch and output isolation checks; fake Python never trains a model."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MacSmokeLauncherTests(unittest.TestCase):
    def invoke(self, folder, command, *args, fail=False, **extra):
        fake = folder/'fake python'
        fake.write_text(
            '#!/usr/bin/env python3\n'
            'import json,os,sys\n'
            'with open(os.environ["MAC_TEST_CALLS"],"a") as f:\n'
            ' f.write(json.dumps({"args":sys.argv[1:],"overrides":{k:v for k,v in os.environ.items() if k.startswith("X_")},"device":os.environ.get("DEVICE")})+"\\n")\n'
            'raise SystemExit(int(os.environ.get("MAC_TEST_EXIT","0")))\n')
        fake.chmod(0o755)
        env = dict({k:v for k,v in os.environ.items() if not k.startswith('X_')}, PYTHON=str(fake), MAC_SMOKE_OUTPUT=str(folder/'outputs with spaces'),
                   MAC_TEST_CALLS=str(folder/'calls.jsonl'), MAC_TEST_EXIT='7' if fail else '0')
        env.pop('X_DATASET', None)
        env.update(extra)
        return subprocess.run(['bash',str(ROOT/'mac_smoke.sh'),command,*args],env=env,cwd=folder,
                              capture_output=True,text=True,timeout=20)

    def calls(self, folder):
        return [json.loads(s) for s in (folder/'calls.jsonl').read_text().splitlines()]

    def test_dataset_override_cannot_be_silently_discarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            r=self.invoke(p,'exp2',X_RNN_SET='rnn_arm.dataset=electricity')
            self.assertEqual(r.returncode,2,r.stdout+r.stderr)
            self.assertIn('conflicts',r.stderr)
            self.assertFalse((p/'outputs with spaces').exists())
            self.assertFalse((p/'calls.jsonl').exists())

    def test_dry_run_creates_nothing_and_uses_paper_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); r=self.invoke(p,'all','--dry-run')
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertIn('diagnostics.rnn_decoupling',r.stdout)
            self.assertIn('rst.sh exp1 smoke',r.stdout)
            self.assertIn('diagnostics.mac_mps_check',r.stdout)
            self.assertFalse((p/'outputs with spaces').exists())
            self.assertFalse((p/'calls.jsonl').exists())

    def test_decoupling_forces_cpu_smoke_and_clears_campaign_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); r=self.invoke(p,'exp1',X_DATASET='synthetic',X_NAV_STAGE='validation',
                X_RNN_SET='rnn_arm.hidden_size=2048',X_NAV_PARETO_EXPORT='1')
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            calls=self.calls(p); self.assertEqual(len(calls),1)
            a=calls[0]['args']
            self.assertEqual(a[:6],['-m','diagnostics.rnn_decoupling','--profile','smoke','--device','cpu'])
            self.assertEqual(Path(a[a.index('--output-dir')+1]).name, 'exp1_decoupling_smoke')
            self.assertEqual(calls[0]['overrides'],{})
            self.assertTrue((p/'outputs with spaces'/'exp1_decoupling_smoke'/'launch.log').is_file())

    def test_maintenance_runs_simulation_and_analysis_and_mps_is_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); r=self.invoke(p,'all','--dataset','synthetic',X_RNN_ARM='1',X_DATASET='synthetic')
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            calls=self.calls(p)
            self.assertEqual(len(calls),4)
            self.assertTrue(calls[1]['args'][0].endswith('/run.py'))
            self.assertIn('rnn_arm.device=cpu',calls[1]['args'])
            self.assertEqual(calls[1]['args'][calls[1]['args'].index('--dataset')+1],'synthetic')
            self.assertTrue(calls[2]['args'][0].endswith('/plot.py'))
            self.assertEqual(calls[3]['args'][:2],['-m','diagnostics.mac_mps_check'])
            self.assertIn('local synthetic execution checks; task=exp1',
                          (p/'outputs with spaces'/'exp1_decoupling_smoke'/'launch.log').read_text())
            self.assertTrue((p/'outputs with spaces'/'exp2_acquisition_maintenance_smoke'/'launch.log').is_file())
            self.assertTrue((p/'outputs with spaces'/'mps_check'/'launch.log').is_file())

    def test_electricity_routes_both_experiments_without_synthetic_mps(self):
        for explicit in (False,True):
            for preflight in (False,True):
                with self.subTest(explicit=explicit,preflight=preflight), tempfile.TemporaryDirectory() as tmp:
                    p=Path(tmp)
                    args=['--dataset','electricity'] if explicit else []
                    if preflight: args.append('--preflight')
                    r=self.invoke(p,'all',*args,**({} if explicit else {'X_DATASET':'electricity'}))
                    self.assertEqual(r.returncode,0,r.stdout+r.stderr)
                    calls=self.calls(p)
                    self.assertEqual(len(calls),3)
                    first=calls[0]['args']
                    self.assertEqual(first[first.index('--dataset')+1],'electricity')
                    role='preflight' if preflight else 'smoke'
                    self.assertEqual(Path(first[first.index('--output-dir')+1]).name,f'exp1_decoupling_electricity_{role}')
                    self.assertEqual('--preflight' in first,preflight)
                    for call in calls[1:]:
                        self.assertEqual(call['args'][call['args'].index('--dataset')+1],'electricity')
                        self.assertEqual('--preflight' in call['args'],preflight)
                    self.assertFalse(any('diagnostics.mac_mps_check' in c['args'] for c in calls))

    def test_electricity_dry_run_and_data_paths_with_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            data=p/'custom electricity.npz'
            data.write_bytes(b'fake data; Python workload is mocked')
            data.with_suffix('.json').write_text('{}')
            r=self.invoke(p,'all','--dataset','electricity','--data-path',str(data),'--dry-run')
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertFalse((p/'outputs with spaces').exists())
            self.assertFalse((p/'calls.jsonl').exists())
            r=self.invoke(p,'exp1','--dataset','electricity','--data-path',str(data))
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            args=self.calls(p)[0]['args']
            self.assertEqual(args[args.index('--data-path')+1],str(data))

    def test_invalid_electricity_routes_fail_before_outputs(self):
        for command,args in [('mps',['--dataset','electricity']),
                             ('exp1',['--preflight']),
                             ('exp2',['--dataset','electricity','--data-path','missing-electricity.npz'])]:
            with self.subTest(command=command,args=args), tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp); r=self.invoke(p,command,*args)
                self.assertEqual(r.returncode,2,r.stdout+r.stderr)
                self.assertFalse((p/'outputs with spaces').exists())
                self.assertFalse((p/'calls.jsonl').exists())

    def test_conflicting_or_invalid_dataset_is_rejected_before_outputs(self):
        cases = [
            (('--dataset','synthetic'), {'X_DATASET':'electricity'}),
            (('--dataset','electricity'), {'X_DATASET':'synthetic'}),
            (('--dataset','synthetic','--dataset','electricity'), {}),
            (('--dataset','unknown'), {}),
            (('--dataset',), {}),
        ]
        for args, env in cases:
            with self.subTest(args=args,env=env), tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp); r=self.invoke(p,'exp1',*args,**env)
                self.assertEqual(r.returncode,2,r.stdout+r.stderr)
                self.assertFalse((p/'outputs with spaces').exists())
                self.assertFalse((p/'calls.jsonl').exists())

    def test_default_output_uses_official_folders_and_dry_run_accepts_option_order(self):
        for args in (('--dataset','synthetic','--dry-run'), ('--dry-run','--dataset','synthetic')):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp); r=self.invoke(p,'all',*args,MAC_SMOKE_OUTPUT='')
                self.assertEqual(r.returncode,0,r.stdout+r.stderr)
                self.assertIn(str(ROOT/'results'/'exp1_decoupling_smoke'),r.stdout)
                self.assertNotIn('/mac_smoke_synthetic_',r.stdout)
                output = Path(r.stdout.splitlines()[0].removeprefix('Output root: '))
                self.assertEqual(output,ROOT/'results')
                self.assertFalse((p/'calls.jsonl').exists())

    def test_failures_stop_and_existing_outputs_are_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); r=self.invoke(p,'all',fail=True)
            self.assertEqual(r.returncode,7,r.stdout+r.stderr)
            self.assertEqual(len(self.calls(p)),1)
            log=(p/'outputs with spaces'/'exp1_decoupling_smoke'/'launch.log').read_text()
            self.assertIn('[exit] status=7',log)
            r=self.invoke(p,'all')
            self.assertEqual(r.returncode,2,r.stdout+r.stderr)
            self.assertEqual(len(self.calls(p)),1)

    def test_existing_parent_allowed_and_all_targets_checked_before_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            output=p/'outputs with spaces'
            output.mkdir()
            (output/'exp2_acquisition_maintenance_smoke').mkdir()
            r=self.invoke(p,'all')
            self.assertEqual(r.returncode,2,r.stdout+r.stderr)
            self.assertFalse((output/'exp1_decoupling_smoke').exists())
            self.assertFalse((p/'calls.jsonl').exists())
            r=self.invoke(p,'exp1')
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            self.assertTrue((output/'exp1_decoupling_smoke'/'launch.log').is_file())
            self.assertFalse(any(output.glob('mac_smoke_*')))

    def test_maintenance_collects_shell_logs_on_success_and_failure(self):
        for fail in (False,True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)
                r=self.invoke(p,'exp2',fail=fail)
                self.assertEqual(r.returncode,7 if fail else 0,r.stdout+r.stderr)
                output=p/'outputs with spaces'
                archive=output/'exp2_acquisition_maintenance_smoke'
                self.assertTrue((archive/'run.log').is_file())
                self.assertEqual((archive/'plot.log').is_file(),not fail)
                self.assertFalse(list(output.glob('*.log')))
                self.assertIn(f'[exit] status={7 if fail else 0}',(archive/'run.log').read_text())

    def test_all_refuses_shared_log_before_start_including_broken_symlink(self):
        for prefix in ('rst','plot'):
            for symlink in (False,True):
                with self.subTest(prefix=prefix,symlink=symlink), tempfile.TemporaryDirectory() as tmp:
                    p=Path(tmp)
                    output=p/'outputs with spaces';output.mkdir()
                    log=output/f'{prefix}_exp2_acquisition_maintenance_smoke.log'
                    if symlink: log.symlink_to(output/'missing-log')
                    else: log.write_text('preserved historical log\n')
                    r=self.invoke(p,'all')
                    self.assertEqual(r.returncode,2,r.stdout+r.stderr)
                    self.assertFalse((p/'calls.jsonl').exists())
                    self.assertFalse((output/'exp1_decoupling_smoke').exists())
                    if not symlink: self.assertEqual(log.read_text(),'preserved historical log\n')

    def test_rejects_full_or_unknown_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for args in [('exp1','full'),('exp3',),('electricity',)]:
                r=self.invoke(p,*args)
                self.assertEqual(r.returncode,2,r.stdout+r.stderr)
            self.assertFalse((p/'calls.jsonl').exists())


if __name__=='__main__':
    unittest.main()
