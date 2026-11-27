"""Supplementary plans never launch measurements through the plot route."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ExtensionLauncherTests(unittest.TestCase):
    def invoke(self, root, *, plotting=False, stage='lyapunov_extension', **values):
        fake = root/'fake-python'
        fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$FAKE_ARGS"\n'
            'printf "%s\\n" "OMP_NUM_THREADS=${OMP_NUM_THREADS-}" '
            '"OMP_THREAD_LIMIT=${OMP_THREAD_LIMIT-}" '
            '"VECLIB_MAXIMUM_THREADS=${VECLIB_MAXIMUM_THREADS-}" '
            '"OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS-}" '
            '"MKL_NUM_THREADS=${MKL_NUM_THREADS-}" "BLIS_NUM_THREADS=${BLIS_NUM_THREADS-}" > "$FAKE_ARGS.env"\n'
            'exit "${FAKE_EXIT:-0}"\n')
        fake.chmod(0o755)
        env = {k:v for k,v in os.environ.items() if not k.startswith(('X_', 'RST_')) and k not in ('PROFILE', 'OUTDIR', 'RESULTS_DIR', 'DEVICE', 'FOREGROUND')}
        env.update(PYTHON=str(fake), RESULTS_DIR=str(root/'results'), FAKE_ARGS=str(root/'args'),
                   MPLCONFIGDIR=str(root/'mpl'), X_NAV_STAGE=stage, X_NAV_SOURCE=str(root/'parent with spaces'))
        if not plotting:
            env.update(X_NAV_PROTOCOL=str(root/'protocol with spaces.json'))
        if stage == 'front_refinement' and not plotting:
            env.update(X_NAV_REACH_SOURCE=str(root/'reach parent'))
        env.update(values)
        return subprocess.run(['bash', str(ROOT/('plot_all.sh' if plotting else 'rst.sh')), 'exp2', 'full'],
            env=env, cwd=root, capture_output=True, text=True, timeout=15)

    def test_each_extension_defaults_to_foreground_plan(self):
        for stage in ('lyapunov_extension', 'reach_extension', 'front_refinement'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                result=self.invoke(root, stage=stage)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                args=(root/'args').read_text().splitlines()
                self.assertEqual(args[:2], ['-m', 'rstlib.experiments.rnn_navigation_'+stage])
                self.assertIn('--plan-only', args)
                self.assertNotIn('--execute', args)
                self.assertIn(str(root/'protocol with spaces.json'), args)
                self.assertEqual(args[args.index('--output')+1],
                                 str(root/'results'/f'exp3_navigation_{stage}_full'/'rnn'))
                if stage == 'front_refinement':
                    self.assertEqual(args[args.index('--front-source')+1],
                        str(root/'results'/'exp3_navigation_development_full'/'pareto_front'))
                self.assertFalse(list((root/'results').glob('*.pid')))
                self.assertNotIn('Launching', result.stdout)
                plan_log=root/'results'/f'plan_exp3_navigation_{stage}_full.log'
                self.assertIn('[exit] status=0', plan_log.read_text())
                self.assertFalse((root/'results'/f'rst_exp3_navigation_{stage}_full.log').exists())

    def test_refinement_front_follows_legacy_bank_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            legacy=root/'results'/'exp2_development_full'/'rnn'
            legacy.mkdir(parents=True)
            result=self.invoke(root, stage='front_refinement')
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            args=(root/'args').read_text().splitlines()
            self.assertEqual(args[args.index('--front-source')+1],
                             str(legacy.parent/'pareto_front'))
            (root/'args').unlink()
            explicit=root/'custom front'
            result=self.invoke(root, stage='front_refinement', X_NAV_FRONT_SOURCE=str(explicit))
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            args=(root/'args').read_text().splitlines()
            self.assertEqual(args[args.index('--front-source')+1], str(explicit))

    def test_execution_is_explicit_and_failure_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            result=self.invoke(root, stage='front_refinement', X_NAV_EXECUTE='1', FOREGROUND='1',
                DEVICE='cuda', FAKE_EXIT='7', X_NAV_OUTPUT=str(root/'new output'),
                X_NAV_REFINEMENT_PHASE='confirmation', X_NAV_CALIBRATION_SOURCE=str(root/'calibration'))
            self.assertEqual(result.returncode, 7, result.stdout+result.stderr)
            args=(root/'args').read_text().splitlines()
            self.assertIn('--execute', args)
            self.assertNotIn('--plan-only', args)
            self.assertEqual(args[args.index('--output')+1], str(root/'new output'))
            self.assertEqual(args[args.index('--stage')+1], 'confirmation')
            execution_log=root/'results'/'rst_exp3_navigation_front_refinement_full.log'
            self.assertIn('[exit] status=7', execution_log.read_text())
            self.assertFalse((root/'results'/'plan_exp3_navigation_front_refinement_full.log').exists())

    def test_cpu_budget_forwarded_and_native_limits_scoped_to_lyapunov(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            result=self.invoke(root, DEVICE='cpu', X_NAV_CPU_THREADS='2', OMP_NUM_THREADS='7', OMP_THREAD_LIMIT='7')
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            args=(root/'args').read_text().splitlines()
            self.assertEqual(args[args.index('--cpu-threads')+1], '2')
            limits=dict(line.split('=', 1) for line in (root/'args.env').read_text().splitlines())
            self.assertEqual(set(limits.values()), {'2'})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            result=self.invoke(root, stage='reach_extension', OMP_NUM_THREADS='7')
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertNotIn('--cpu-threads', (root/'args').read_text().splitlines())
            self.assertIn('OMP_NUM_THREADS=7', (root/'args.env').read_text().splitlines())

    def test_plot_dispatch_only_reads_completed_extension(self):
        for stage in ('lyapunov_extension', 'reach_extension', 'front_refinement'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                result=self.invoke(root, plotting=True, stage=stage)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                args=(root/'args').read_text().splitlines()
                self.assertEqual(args[:2], ['-m', 'rstlib.analysis.navigation_'+stage])
                self.assertEqual(args[args.index('--output')+1], str(root/'parent with spaces'/'analysis'))
                self.assertFalse({'--device', '--execute', '--protocol', '--resume'} & set(args))

    def test_rejects_ambiguous_or_cross_stage_options_before_dispatch(self):
        cases=[dict(X_NAV_SOURCE=''), dict(X_NAV_PROTOCOL=''), dict(X_NAV_EXECUTE='1', X_NAV_PLAN_ONLY='1'),
               dict(DEVICE='mps'), dict(stage='front_refinement', X_NAV_REFINEMENT_PHASE='confirmation'),
               dict(X_NAV_SET='navigation.lyapunov_trajectories=8'),
               dict(stage='development'), dict(plotting=True, X_NAV_EXECUTE='1'),
               dict(X_NAV_CPU_THREADS='0'), dict(X_NAV_CPU_THREADS='2.5'),
               dict(stage='reach_extension', X_NAV_CPU_THREADS='2'),
               dict(DEVICE='cuda', X_NAV_CPU_THREADS='2')]
        for values in cases:
            with self.subTest(values=values), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);result=self.invoke(root, **values)
                self.assertEqual(result.returncode, 2, result.stdout+result.stderr)
                self.assertFalse((root/'args').exists())


if __name__ == '__main__':
    unittest.main()
