import unittest

from rstlib.experiments.navigation_pilot_report import requested_prefixes


class RequestedPrefixTests(unittest.TestCase):
    def test_unknown_short_lag_prevents_attainment_of_longer_request(self):
        rows = [dict(tau=t, threshold_classification=s)
                for t, s in [(30., "pass"), (100., "unresolved"), (300., "pass")]]
        self.assertEqual([r["status"] for r in requested_prefixes(rows)],
                         ["attained", "unresolved", "unresolved"])

    def test_observed_failure_resolves_prefix_even_with_an_unknown(self):
        rows = [dict(tau=t, threshold_classification=s)
                for t, s in [(30., "unresolved"), (100., "fail"), (300., "pass")]]
        actual = requested_prefixes(rows)
        self.assertEqual([r["status"] for r in actual], ["unresolved", "failed", "failed"])
        self.assertEqual(actual[-1]["measured_prefix"], [30., 100., 300.])


if __name__ == "__main__":
    unittest.main()
