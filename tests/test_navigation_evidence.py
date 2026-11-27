import unittest

from rstlib.analysis.navigation_evidence import summarize_evidence


class EvidenceTests(unittest.TestCase):
    def test_paired_direction_and_fit_flags_not_automatic_verdicts(self):
        candidates = [dict(candidate_id='a', kappa_act=1., eta_G=.1),
                      dict(candidate_id='b', kappa_act=1., eta_G=.2)]
        records = []
        for s in [1, 2, 3]:
            for c, information, gain in [('a', 2., .3), ('b', 3., .1)]:
                records.append(dict(candidate_id=c, seed=s, beta=.5, information=information,
                    empirical_information=information-.5, gain_norm=gain, gain_kappa=gain,
                    gain_eta=0., scalar_pullback_trace=information*gain**2, family_adequate=c=='b'))
        report = summarize_evidence(records, candidates, [1,2,3],
            dict(shared=dict(tau_min=1., tau_max=100.), navigation=dict(stage='validation')))
        pair = report['paired_diffusion_contrasts'][0]['metrics']
        self.assertEqual(pair['information']['positive_pairs'], 3)
        self.assertEqual(pair['gain_norm']['negative_pairs'], 3)
        self.assertEqual(report['candidates'][0]['family_flagged'], 3)
        self.assertEqual(report['candidates'][1]['matched_beta_unresolved'], 0)
        self.assertEqual(report['candidates'][1]['stationary_minus_training_beta']['n'], 0)
        self.assertNotIn('confirmed', report)
        self.assertEqual(report['stage'], 'validation')


if __name__ == '__main__':
    unittest.main()
