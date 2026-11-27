"""New theory diagnostics remain separate from data-only plotting and training."""
from pathlib import Path
import tempfile
import unittest

from tests.test_navigation_followup_launcher import FollowupLauncherTests
from rstlib.core.io_utils import experiment_run_name


class TheoryLauncherTests(unittest.TestCase):
    launch = FollowupLauncherTests.launch

    def test_separate_parents_outputs_resume_and_root_logs(self):
        for stage in ('exchange', 'mechanism'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                result = self.launch(root, stage, X_NAV_RESUME='1')
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                args = (root/'args.txt').read_text().splitlines()
                self.assertEqual(args[:2], ['-m', f'rstlib.experiments.rnn_navigation_{stage}'])
                self.assertEqual(args[args.index('--source')+1], str(root/'exp3_navigation_development_smoke/rnn'))
                self.assertEqual(args[args.index('--output')+1], str(root/f'exp3_navigation_{stage}_smoke/rnn'))
                self.assertIn('--resume', args)
                self.assertIn('[exit] status=0', (root/f'rst_exp3_navigation_{stage}_smoke.log').read_text())
                self.assertEqual(experiment_run_name('exp2', 'smoke', navigation_stage=stage), f'exp3_navigation_{stage}_smoke')

    def test_stage_specific_settings_and_saved_data_plot_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.launch(root, 'exchange', X_NAV_EXCHANGE_SET='seed_count=3')
            self.assertEqual(result.returncode, 0, result.stderr)
            args = (root/'args.txt').read_text().splitlines()
            self.assertEqual(args[args.index('--set')+1], 'seed_count=3')
        for stage in ('exchange', 'mechanism'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                result = self.launch(root, stage, 'plot_all.sh')
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                args = (root/'args.txt').read_text().splitlines()
                self.assertEqual(args[args.index('--navigation-stage')+1], stage)
                self.assertNotIn('--device', args)

    def test_cross_stage_or_training_overrides_are_rejected(self):
        for stage in ('exchange', 'mechanism'):
            for overrides in ({'X_NAV_SET':'navigation.seed=1'}, {'X_NAV_SCALING_SET':'test_samples=16'},
                              {'X_NAV_AUDIT_SET':'lyapunov_all=true'}, {'X_NAV_REACH_SOURCE':'parent'}):
                with self.subTest(stage=stage, overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    result = self.launch(root, stage, **overrides)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((root/'args.txt').exists())
        with tempfile.TemporaryDirectory() as tmp:
            self.assertNotEqual(self.launch(Path(tmp), 'mechanism', X_NAV_EXCHANGE_SET='seed_count=3').returncode, 0)


if __name__ == '__main__':
    unittest.main()
