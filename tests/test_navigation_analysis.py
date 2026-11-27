"""Scientific guards for artifact-only Pareto and scaling analysis."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

from rstlib.analysis.navigation_pareto import prefix_bounds, summarize_front, front_figure
from rstlib.analysis.navigation_scaling import finite_window_reference, horizon_slope, summarize_scaling, analyze_scaling
from rstlib.core.navigation_storage import atomic_write_json_gz, read_json
from rstlib.analysis.navigation_measurement import verify_measurements, summarize_measurements
from rstlib.core import navigation_storage as storage


def metric(lo, hi=None):
    hi = lo if hi is None else hi
    return dict(mean_interval=[lo,hi], mean_confidence_interval=[lo,hi], new_seed_prediction_interval=[lo,hi])


def candidate(key, stability, scores):
    return dict(candidate_id=key, admissible=True, n_planned=10,
        origin_resolution=dict(n_resolved=10),
        metrics=dict(beta=metric(.3), stability=metric(stability), reach=metric(math.log(10),math.log(100))),
        gain=dict(norm_of_mean_vector=.2, mean_vector_norm_confidence_interval=[.15,.25]),
        reach_prefix=dict(threshold=.5, scores=[dict(tau=tau, **metric(lo,hi)) for tau,lo,hi in scores]))


def precision(lower,upper,mean=.6):
    return dict(uncertainty_horizon=dict(status="interval",lower=lower,upper=upper),
        mean_horizon=dict(status="interval",lower=lower,upper=upper),
        scores=[dict(tau=10.,mean=mean,standard_error=.01,simultaneous_interval=[mean-.04,mean+.04],
                     threshold_classification="pass" if mean-.04 >= .5 else "unresolved")])


def scaling_record(key="a",seed=1,beta=.5):
    return dict(candidate_id=key,seed=seed,status="complete",numerical_resolved=True,
        matched_spectrum=dict(pooled_fit=dict(beta_hat=beta,numerical_resolved=True,family_adequate=True),
                              empirical_log_tau_variance=2.),
        mean_over_fits=[dict(train_samples=4096,precision=precision(10,20)),
                        dict(train_samples=8192,precision=precision(20,40))],
        fits=[dict(train_samples=n,training_scores=[.95]) for n in (4096,8192) for _ in range(3)])


class NavigationAnalysisTests(unittest.TestCase):
    def test_prefix_cannot_skip_uncertain_earlier_lag(self):
        row = candidate("a",.2,[(10,.7,.8),(20,.4,.7),(30,.7,.8),(100,.1,.3)])
        bounds = prefix_bounds(row)
        self.assertEqual(bounds["lower"],10)
        self.assertEqual(bounds["upper"],100)

    def test_front_is_of_conservative_coordinates_not_latent_horizons(self):
        rows = [candidate("a",.2,[(10,.7,.8),(20,.3,.4)]),
                candidate("b",.3,[(10,.7,.8),(20,.4,.7)]),
                candidate("c",.1,[(10,.7,.8),(20,.7,.8)])]
        chart = [dict(candidate_id=k,kappa_act=1.,eta_G=.01,interior=False) for k in "abc"]
        report = summarize_front(dict(candidates=rows),chart)
        self.assertEqual(report["conservative_front_candidate_ids"],["b","c"])
        self.assertEqual(report["rows"][0]["conservative_coordinate_dominated_by"],["b"])
        self.assertIn("do not establish equal",report["front_scope"])
        self.assertIsNone(report["rows"][2]["reach"]["upper"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"front.png"
            front_figure(report,path,400)
            self.assertGreater(path.stat().st_size,1000)

    def test_finite_window_reference_is_not_constant_half(self):
        broad = finite_window_reference(.1,math.log(12000))
        narrow = finite_window_reference(.7,math.log(12000))
        self.assertAlmostEqual(broad["elasticity"],-11.63,places=1)
        self.assertAlmostEqual(narrow["elasticity"],-.587,places=3)
        near_zero = finite_window_reference(1e-6,math.log(12000))
        self.assertAlmostEqual(near_zero["information"],math.log(12000)**2/12,places=8)
        self.assertLess(near_zero["elasticity"],-1e8)

    def test_censored_horizon_cannot_become_midpoint_slope(self):
        open_slope = horizon_slope(dict(lower=10,upper=20),dict(lower=40,upper=None),4096,8192)
        self.assertAlmostEqual(open_slope["lower"],1)
        self.assertIsNone(open_slope["upper"])
        closed = horizon_slope(dict(lower=10,upper=20),dict(lower=20,upper=40),4096,8192)
        self.assertEqual([closed["lower"],closed["upper"]],[0.,2.])

    def test_scaling_retains_failed_origins_and_pairs_only_same_seed(self):
        records = [scaling_record(),scaling_record("b",1,.25),scaling_record("c",2,.25),
                   dict(candidate_id="d",seed=2,status="numerical_failure")]
        report = summarize_scaling(records,log_window=math.log(12000))
        self.assertEqual(len(report["records"]),4)
        self.assertEqual(len(report["fixed_budget_cross_beta_secants"]),2)
        self.assertEqual(report["fixed_budget_cross_beta_secants"][0]["first_candidate_id"],"a")
        self.assertAlmostEqual(report["scores"][0]["training_minus_held_out"],.35)
        self.assertTrue(report["compatibility_verdict"].startswith("not_assessed"))
        self.assertEqual(report["horizon_sample_budget_slopes"][0]["asymptotic_kappa2_reference"],1.)

    def test_artifact_analysis_verifies_completion_and_dpi(self):
        digest = lambda value:hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result=[scaling_record()]
            plan=dict(spectral_support=dict(tau_min=10,tau_max=120000))
            identity=dict(plan=plan)
            summary=dict(status="complete",results_sha256=digest(result),plan_sha256=digest(plan),identity_sha256=digest(identity))
            for name,payload in (("results",result),("plan",plan),("scaling_identity",identity),("summary",summary)):
                atomic_write_json_gz(root/f"{name}.json.gz",payload)
            with self.assertRaisesRegex(ValueError,"400 dpi"):
                analyze_scaling(root,dpi=100)
            paths=analyze_scaling(root,dpi=400)
            self.assertTrue(all(path.exists() for path in paths))
            report=read_json(root/"navigation_scaling_analysis.json.gz")
            self.assertAlmostEqual(report["log_time_scale_window"],math.log(12000))
            result[0]["seed"]=99
            atomic_write_json_gz(root/"results.json.gz",result)
            with self.assertRaisesRegex(ValueError,"differs from"):
                analyze_scaling(root,dpi=400)

    def test_measurement_aggregate_is_bound_to_terminal_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            origin=dict(candidate_id="a",seed=1,measurement_role="interior")
            plan=dict(selected_origins=[origin])
            identity=dict(plan=plan)
            digest=lambda value:hashlib.sha256(storage._canonical(value)).hexdigest()
            records=[]
            for phase,status in (("readout","complete"),("spectrum","measured")):
                result=dict(status=status,optimizer_updates=0)
                row=dict(result,**origin,phase=phase)
                records.append(row)
                job=root/"measurements/a_s1"/phase
                job.mkdir(parents=True)
                job_identity=dict(measurement=identity)
                state=dict(result=result)
                atomic_write_json_gz(job/"checkpoint/identity.json.gz",dict(identity=job_identity,identity_sha256=digest(job_identity)))
                atomic_write_json_gz(job/"terminal.json.gz",dict(state=state,state_sha256=digest(state),identity_sha256=digest(job_identity)))
            for name,value in (("results",records),("summary",dict(status="complete")),("plan",plan),("measurement_identity",identity)):
                atomic_write_json_gz(root/f"{name}.json.gz",value)
            verified,_,_,_=verify_measurements(root)
            self.assertEqual(verified,records)
            records[0]["optimizer_updates"]=1
            atomic_write_json_gz(root/"results.json.gz",records)
            with self.assertRaisesRegex(ValueError,"terminal result"):
                verify_measurements(root)


if __name__ == "__main__":
    unittest.main()
