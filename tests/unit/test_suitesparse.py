"""
Tests for reusing factorizations in the SuiteSparse solvers.
"""

import unittest
from unittest.mock import patch

import numpy as np
from kvxopt import matrix, spmatrix

import andes
from andes.linsolvers.suitesparse import KLUSolver, UMFPACKSolver


def make_A(values=(4.0, 1.0, 1.0, 3.0, 2.0), rows=(0, 1, 0, 1, 2), cols=(0, 0, 1, 1, 2)):
    return spmatrix(values, rows, cols, (3, 3), 'd')


class TestFactorizationReuse(unittest.TestCase):
    """
    ``solve`` must skip the numeric factorization only if the matrix is unchanged.
    """

    def check(self, second_A, n_numeric, before_second=None):
        """
        Solve with the default matrix and ``second_A``, and count numeric factorizations.
        """
        for cls in (KLUSolver, UMFPACKSolver):
            with self.subTest(solver=cls.__name__):
                solver = cls()
                with patch.object(solver, '_numeric', wraps=solver._numeric) as numeric:
                    solver.solve(make_A(), matrix([1.0, 2.0, 3.0]))
                    if before_second is not None:
                        before_second(solver)

                    x = solver.solve(second_A, matrix([3.0, 2.0, 1.0]))
                    expected = np.linalg.solve(np.array(matrix(second_A)), [3.0, 2.0, 1.0])

                    np.testing.assert_allclose(x, expected, rtol=1e-12)
                    self.assertEqual(numeric.call_count, n_numeric)

    def test_same_matrix(self):
        self.check(make_A(), 1)

    def test_changed_value(self):
        self.check(make_A(values=(5.0, 1.0, 1.0, 3.0, 2.0)), 2)

    def test_changed_pattern_same_values(self):
        def request_symbolic(solver):
            solver.factorize = True

        # same values and column pointers as the default matrix, but a different row index
        A = make_A(rows=(0, 2, 0, 1, 2))
        self.check(A, 2, request_symbolic)

    def test_factorize_flag(self):
        def request_symbolic(solver):
            solver.factorize = True

        self.check(make_A(), 2, request_symbolic)

    def test_clear(self):
        self.check(make_A(), 2, lambda solver: solver.clear())

    def test_in_place_change(self):
        for cls in (KLUSolver, UMFPACKSolver):
            with self.subTest(solver=cls.__name__):
                solver = cls()
                A = make_A()
                solver.solve(A, matrix([1.0, 2.0, 3.0]))
                A[2, 2] = 4.0
                x = solver.solve(A, matrix([1.0, 2.0, 4.0]))
                self.assertAlmostEqual(x[2], 1.0)

    def test_singular_then_valid(self):
        """
        A failed factorization must not leave a stale one behind.
        """
        for cls in (KLUSolver, UMFPACKSolver):
            with self.subTest(solver=cls.__name__):
                solver = cls()
                good, singular = make_A(), make_A(values=(4.0, 1.0, 1.0, 3.0, 0.0))
                x0 = solver.solve(good, matrix([1.0, 2.0, 3.0])).copy()

                for _ in range(2):
                    self.assertTrue(np.isnan(solver.solve(singular, matrix([1.0, 2.0, 3.0]))).all())

                np.testing.assert_array_equal(solver.solve(good, matrix([1.0, 2.0, 3.0])), x0)

    def test_changed_pattern_without_flag(self):
        """
        UMFPACK rejects the outdated symbolic factorization, and ``solve`` recovers.

        KLU is not tested because KVXOPT does not check the pattern.
        """
        solver = UMFPACKSolver()
        solver.solve(make_A(), matrix([1.0, 2.0, 3.0]))
        A = make_A(rows=(0, 2, 0, 1, 2))
        expected = np.linalg.solve(np.array(matrix(A)), [3.0, 2.0, 1.0])

        for _ in range(2):
            np.testing.assert_allclose(solver.solve(A, matrix([3.0, 2.0, 1.0])), expected, rtol=1e-12)

    def test_time_domain(self):
        """
        Interleaved systems reuse factorizations independently, with results equal to always factorizing.
        """
        def make_system():
            ss = andes.load(andes.get_case('kundur/kundur_full.xlsx'), default_config=True, no_output=True)
            ss.PFlow.run()
            ss.TDS.config.no_tqdm = 1
            return ss

        reuse, always = make_system(), make_system()

        with patch.object(always.TDS.solver.worker, '_is_factorized', return_value=False), \
                patch.object(reuse.TDS.solver.worker, '_numeric',
                             wraps=reuse.TDS.solver.worker._numeric) as numeric, \
                patch.object(reuse.TDS.solver.worker, '_solve',
                             wraps=reuse.TDS.solver.worker._solve) as solve:
            for tf in (1.0, 2.5):  # the line trips at 2 s
                for ss in (reuse, always):
                    ss.TDS.config.tf = tf
                    self.assertTrue(ss.TDS.run(no_summary=True))

        self.assertLess(numeric.call_count, solve.call_count)
        np.testing.assert_array_equal(reuse.dae.ts.t, always.dae.ts.t)
        np.testing.assert_array_equal(reuse.dae.ts.x, always.dae.ts.x)
        np.testing.assert_array_equal(reuse.dae.ts.y, always.dae.ts.y)


if __name__ == '__main__':
    unittest.main()
