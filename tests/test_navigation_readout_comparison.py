"""Equal-budget algebra, independent checks, immutable backbones and recovery."""
import copy
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rstlib.experiments import navigation_readout_comparison as probe
from rstlib.experiments import rnn_navigation_readout as runner
from rstlib.analysis.navigation_readout import summarize
from rstlib.experiments.navigation_audit_io import AuditJob
from rstlib.experiments.emergent import _build_free_gate_rnn, _torch
from rstlib.experiments.rnn_navigation import model_fingerprint

ROOT=Path(__file__).resolve().parents[1]


def recipe():
    return dict(seed=123,input_dim=1,samples_per_fit=16,fitting_blocks=3,
        original_ridge=.001,ridges=[.0001,.001,.01],taus=[2.,4.],threshold=.5,alpha=.05,
        primary_tau=4.,test_replicates=3,test_samples=24,warmup_steps=8,history_steps=12,chunk_steps=7)


def state():
    model=_build_free_gate_rnn(1,4,.4,1.,'cpu',31,tau_init_max=20.,gate_tau_max=1000.)
    return dict(model=model.eval().requires_grad_(False),device='cpu')


class ReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=_torch().get_num_threads();_torch().set_num_threads(1)

    @classmethod
    def tearDownClass(cls):_torch().set_num_threads(cls.threads)

    def run_probe(self,path,job=None):
        s=state();before=model_fingerprint(s['model'])
        result=probe.run_comparison(s,recipe(),np.zeros((3,5,2)),job or AuditJob(path,{'test':1}))
        self.assertEqual(before,model_fingerprint(s['model']))
        return result

    def test_pooled_and_ensemble_algebra_and_saved_scores(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root);r=self.run_probe(p)
            self.assertEqual(r['status'],'complete');self.assertEqual(r['optimizer_updates'],0)
            self.assertEqual(len(r['evaluations']),6)
            xs=[];ys=[]
            for name in r['training_chunks']:
                with np.load(p/name) as z:xs.append(z['features']);ys.append(z['targets'])
            x=np.concatenate(xs).astype(float);y=np.concatenate(ys)
            with np.load(p/'readout_weights.npz') as z:w=z['weights']
            methods={m['id']:j for j,m in enumerate(r['methods'])}
            for j,a in enumerate(recipe()['ridges']):
                expected=probe.ridge_weights(x.T@x,x.T@y,len(x),a)
                np.testing.assert_allclose(w[methods[f'pooled_r{j}']],expected,atol=1e-11)
                np.testing.assert_allclose(w[methods[f'ensemble_r{j}']],np.mean([w[methods[f'individual_r{j}_fit{k}']] for k in range(3)],axis=0))
            sse=sum(np.load(p/n)['squared_error_sum'] for n in r['evaluation_chunks'] if n.startswith('comparison000'))
            np.testing.assert_allclose(r['evaluations'][0]['scores'],1-sse/24/np.asarray(probe.kernel_reference_variances([2.,4.])))
            record=dict(r,candidate_id='a',seed=1,measurement_role='middle')
            report=summarize([record])
            changed=copy.deepcopy(record)
            for e in changed['evaluations']:
                if e['suite']=='check':e['scores']=(np.asarray(e['scores'])*-100).tolist()
            self.assertEqual(report['diagnostic_nominee'],summarize([changed])['diagnostic_nominee'])
            self.assertNotEqual(r['history_hashes']['comparison:0'],r['history_hashes']['check:0'])
            # The mean-score endpoint and prediction ensemble remain separate.
            points={x['method']:x for x in report['scores'] if x['suite']=='comparison' and x['tau']==4.}
            self.assertGreaterEqual(points['ensemble_r1']['mean']+1e-12,points['mean_scores_r1']['mean'])

    def test_resume_matches_uninterrupted_and_terminal_does_no_forward(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);expected=self.run_probe(root/'full')
            job=AuditJob(root/'resume',{'test':1});commit=job.commit
            def interrupt():
                commit()
                p=job.state.get('progress',{})
                if p.get('role')=='comparison' and p.get('phase')=='score' and p.get('cursor')==7:
                    raise InterruptedError('simulated crash')
            job.commit=interrupt
            with self.assertRaises(InterruptedError):self.run_probe(root/'resume',job)
            actual=self.run_probe(root/'resume',AuditJob(root/'resume',{'test':1},resume=True))
            self.assertEqual(actual,expected)
            with patch.object(probe,'_features',side_effect=AssertionError('forward on terminal resume')):
                self.assertEqual(self.run_probe(root/'resume',AuditJob(root/'resume',{'test':1},resume=True)),expected)

    def test_failure_terminal_and_recipe_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            job=AuditJob(root,{'test':1})
            with patch.object(probe,'_features',side_effect=FloatingPointError('bad features')):
                r=self.run_probe(root,job)
            self.assertEqual(r['status'],'numerical_failure')
            self.assertEqual(self.run_probe(root,AuditJob(root,{'test':1},resume=True)),r)
            changed=recipe();changed['test_samples']+=1
            with self.assertRaises(runner.storage.IdentityMismatch):
                probe.run_comparison(state(),changed,np.zeros((3,5,2)),AuditJob(root,{'test':1},resume=True))

    def test_selection_keeps_unavailable_and_uses_declared_seed_roles(self):
        records=[dict(candidate_id=f'k{k}_e{e}',seed=s,kappa_act=x,eta_G=y,origin_model_sha256=None)
            for k,x in enumerate([.00125,.0025,.005]) for e,y in enumerate([.003,.009,.081]) for s in range(10)]
        selected=runner.select_records(records)
        self.assertEqual(len(selected),9);self.assertEqual({r['seed'] for r in selected},{0,5,9})
        self.assertTrue(all(r['origin_model_sha256'] is None for r in selected))

    def test_stream_roles_disjoint(self):
        streams=[probe.stream_rng(recipe(),role,0,1).normal(size=10) for role in ['fit','comparison','check']]
        self.assertFalse(np.array_equal(streams[0],streams[1]));self.assertFalse(np.array_equal(streams[1],streams[2]))


class LauncherTests(unittest.TestCase):
    def test_launchers_and_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root);fake=p/'python';fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGS"\n');fake.chmod(0o755)
            env={k:v for k,v in os.environ.items() if not k.startswith(('X_','R_','RST_'))}
            env.update(PYTHON=str(fake),RESULTS_DIR=str(p),ARGS=str(p/'args'),X_NAV_STAGE='readout',DEVICE='cpu',FOREGROUND='1')
            for launcher in ['rst.sh','plot_all.sh']:
                r=subprocess.run(['bash',str(ROOT/launcher),'exp2','smoke'],env=env,capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stdout+r.stderr)
                args=(p/'args').read_text()
                if launcher=='rst.sh':
                    self.assertIn('rstlib.experiments.rnn_navigation_readout',args)
                    self.assertIn('exp3_navigation_development_smoke/rnn',args);self.assertIn('exp3_navigation_readout_smoke/rnn',args)
                    self.assertIn('[exit] status=0',(p/'rst_exp3_navigation_readout_smoke.log').read_text())
                else:self.assertIn('--navigation-stage\nreadout',args)
            for key,value in [('X_NAV_SET','navigation.seed=1'),('X_NAV_SCALING_SET','test_samples=1')]:
                r=subprocess.run(['bash',str(ROOT/'rst.sh'),'exp2','smoke'],env={**env,key:value},capture_output=True,text=True)
                self.assertNotEqual(r.returncode,0)


if __name__=='__main__':unittest.main()
