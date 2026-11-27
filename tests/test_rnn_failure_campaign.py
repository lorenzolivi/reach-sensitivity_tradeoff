"""Exact missing-outcome bounds used by acquisition-and-holding inference."""

import copy
import itertools
import unittest


from rstlib.core.rnn_reach import acquisition_missing_sensitivity, exact_binomial_two_sided


class MissingOutcomeTests(unittest.TestCase):
    def test_hypothetical_fifteen_to_one_and_observed_events_preserved(self):
        rows = [dict(rsb_event=True, fisher_event=False) for _ in range(15)]
        rows.append(dict(rsb_event=None, fisher_event=None))
        before = copy.deepcopy(rows)
        result = acquisition_missing_sensitivity(rows)
        self.assertEqual(rows, before)
        self.assertEqual(result["n_unknown_pairs"], 1)
        self.assertEqual(result["adverse_assignment"]["rsb_only"], 15)
        self.assertEqual(result["adverse_assignment"]["fisher_only"], 1)
        self.assertAlmostEqual(result["worst_case_two_sided_p"], 34/65536)
        self.assertTrue(result["supported_for_every_assignment"])
        rows[-1]["fisher_event"] = False
        result = acquisition_missing_sensitivity(rows)
        self.assertEqual(result["adverse_assignment"]["fisher_only"], 0)

    def test_pvalue_envelope_matches_exhaustive_assignment(self):
        for labels in itertools.product((None, False, True), repeat=4):
            rows = [dict(rsb_event=labels[0], fisher_event=labels[1]),
                    dict(rsb_event=labels[2], fisher_event=labels[3])]
            ps, margins = [], []
            for values in itertools.product(*[(False, True) if x is None else (x,) for x in labels]):
                b = sum(values[i] and not values[i+1] for i in (0, 2))
                c = sum(values[i+1] and not values[i] for i in (0, 2))
                ps.append(exact_binomial_two_sided(b, b+c) if b+c else 1.)
                margins.append(b-c)
            got = acquisition_missing_sensitivity(rows)
            self.assertAlmostEqual(got["worst_case_two_sided_p"], max(ps))
            self.assertEqual(got["minimum_discordance_advantage"], min(margins))
        self.assertFalse(acquisition_missing_sensitivity([])["supported_for_every_assignment"])



if __name__ == "__main__":
    unittest.main()
