"""Truth-known checks of the exact Fisher relations behind prop:fisher_factorization.

The diagnostic computes exact 5x5 Fisher matrices by quadrature for tilted
truncated-Pareto log-time laws and records the Schur factorization, the chart
Jacobian identity, the effective-information identity, the partition bound
F_bb >= P(C) I_C(beta), the Loewner bound, and its equivalent Schur form
I_eff >= P(C) I_C(beta). These tests pin the identities to quadrature
precision and require the matrix and effective bounds only where their
hypothesis holds (tilts vanishing on the tail set); the Legendre control must
be *allowed* to violate them, and at this resolution it does.
"""

import unittest

import numpy as np

from rstlib.core.tail_channel import tail_channel_consistency


class TailChannelConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = tail_channel_consistency(betas=(0.05, 0.2, 0.6), widths=(10.0, 40.0), points=4097)

    def test_schur_and_chart_determinant_identities(self) -> None:
        for row in self.rows:
            self.assertTrue(row["determinant_signs_positive"], row)
            self.assertLess(row["schur_logdet_residual"], 1e-8, row)
            self.assertLess(row["chart_logdet_residual"], 1e-6, row)

    def test_effective_information_matches_chart_free_form(self) -> None:
        for row in self.rows:
            self.assertLess(row["chart_ieff_relative_residual"], 1e-6, row)
            self.assertLessEqual(row["I_eff_over_F_bb"], 1.0 + 1e-12, row)

    def test_partition_bound_and_closed_form_tail_information(self) -> None:
        for row in self.rows:
            self.assertGreaterEqual(row["partition_bound_ratio"], 1.0 - 1e-9, row)
            self.assertLess(row["I_tail_relative_residual"], 1e-5, row)

    def test_loewner_and_effective_bounds_where_hypothesis_holds(self) -> None:
        body = [row for row in self.rows if row["loewner_hypothesis_holds"]]
        self.assertTrue(body)
        for row in body:
            self.assertGreaterEqual(row["loewner_min_eigenvalue_normalized"], -1e-9, row)
            self.assertGreaterEqual(row["effective_bound_ratio"], 1.0 - 1e-9, row)

    def test_effective_bound_is_not_automatic(self) -> None:
        control = [row for row in self.rows if not row["loewner_hypothesis_holds"]]
        self.assertTrue(control)
        self.assertTrue(any(row["effective_bound_ratio"] < 1.0 for row in control))
        for row in control:
            self.assertGreaterEqual(row["partition_bound_ratio"], 1.0 - 1e-9, row)

    def test_matrix_and_effective_criteria_agree_in_resolved_default_cells(self) -> None:
        rows = tail_channel_consistency()
        self.assertEqual(len(rows), 20)
        resolved = {"body": [], "legendre": []}
        for row in rows:
            # Do not demand a sign from ill-conditioned solves or near-zero
            # margins. This is a regression tolerance, not an experimental gate.
            if row["condition_number"] >= 1e8:
                continue
            matrix_margin = row["loewner_min_eigenvalue_normalized"]
            effective_margin = row["effective_bound_ratio"] - 1.0
            effective_tolerance = max(1e-9, 64*np.finfo(float).eps*row["condition_number"])
            if abs(matrix_margin) <= 1e-9 or abs(effective_margin) <= effective_tolerance:
                continue
            self.assertTrue(row["determinant_signs_positive"], row)
            self.assertEqual(matrix_margin > 0.0, effective_margin > 0.0, row)
            resolved[row["family"]].append(effective_margin > 0.0)
        self.assertEqual(len(resolved["body"]), 10)
        self.assertEqual(len(resolved["legendre"]), 8)
        self.assertTrue(all(resolved["body"]))
        self.assertEqual(set(resolved["legendre"]), {True, False})

    def test_schur_equivalence_at_and_either_side_of_boundary(self) -> None:
        f_nn = np.diag([0.5, 1.0, 2.0, 3.0])
        f_bn = np.array([0.2, -0.1, 0.3, 0.4])
        jac = np.eye(5)
        jac[0] = [0.4, 0.2, 0.0, -0.1, 0.0]
        q = 0.7
        self.assertGreater(np.linalg.eigvalsh(f_nn).min(), 0.0)
        self.assertNotEqual(np.linalg.det(jac), 0.0)
        for offset in (-1e-5, 0.0, 1e-5):
            f = np.empty((5, 5))
            f[1:, 1:], f[0, 1:], f[1:, 0] = f_nn, f_bn, f_bn
            f[0, 0] = q*(1+offset) + f_bn @ np.linalg.solve(f_nn, f_bn)
            effective_margin = f[0, 0] - f_bn @ np.linalg.solve(f_nn, f_bn) - q
            f_omega = jac.T @ f @ jac
            matrix_margin = np.linalg.eigvalsh(f_omega - q*np.outer(jac[0], jac[0])).min()
            if offset == 0.0:
                self.assertLess(abs(matrix_margin), 1e-12)
                self.assertLess(abs(effective_margin), 1e-12)
            else:
                self.assertEqual(matrix_margin > 0.0, effective_margin > 0.0)
                self.assertEqual(effective_margin > 0.0, offset > 0.0)

    def test_tail_term_approaches_tail_mass_in_exponential_regime(self) -> None:
        wide = max(self.rows, key=lambda row: row["tail_width_times_beta"])
        self.assertGreater(wide["tail_width_times_beta"], 10.0)
        self.assertAlmostEqual(wide["tail_term_times_beta_squared"], wide["tail_mass"], places=3)


if __name__ == "__main__":
    unittest.main()
