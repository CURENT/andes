"""
Tests for reusing sparse factorizations.
"""

import unittest
from unittest.mock import patch

import numpy as np
from kvxopt import matrix, spmatrix

from andes.linsolvers.scipy import SpSolve
from andes.linsolvers.suitesparse import KLUSolver, UMFPACKSolver


def make_A(values=(4.0, 1.0, 1.0, 3.0, 2.0), rows=(0, 1, 0, 1, 2), cols=(0, 0, 1, 1, 2)):
    return spmatrix(values, rows, cols, (3, 3), 'd')


class TestFactorizationReuse(unittest.TestCase):
    """
    ``solve`` must skip the numeric factorization only if the matrix is unchanged.
    """

    def check(self, second_A, n_numeric, before_second=None):
        """
        Count numeric factorizations, reusing the same object if second_A is None.
        """
        for cls in (KLUSolver, UMFPACKSolver):
            with self.subTest(solver=cls.__name__):
                solver = cls()
                with patch.object(solver, '_numeric', wraps=solver._numeric) as numeric:
                    A = make_A()
                    solver.solve(A, matrix([1.0, 2.0, 3.0]), reuse=True)
                    if before_second is not None:
                        before_second(solver)

                    if second_A is not None:
                        A = second_A
                    x = solver.solve(A, matrix([3.0, 2.0, 1.0]), reuse=True)
                    expected = np.linalg.solve(np.array(matrix(A)), [3.0, 2.0, 1.0])

                    np.testing.assert_allclose(x, expected, rtol=1e-12)
                    self.assertEqual(numeric.call_count, n_numeric)

    def test_same_matrix(self):
        self.check(None, 1)

    def test_distinct_equal_matrix(self):
        self.check(make_A(), 2)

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

        self.check(None, 2, request_symbolic)

    def test_clear(self):
        self.check(None, 2, lambda solver: solver.clear())

    def test_in_place_change(self):
        for cls in (KLUSolver, UMFPACKSolver, SpSolve):
            with self.subTest(solver=cls.__name__):
                solver = cls()
                A = make_A()
                solver.solve(A, matrix([1.0, 2.0, 3.0]))
                A[2, 2] = 4.0
                x = solver.solve(A, matrix([1.0, 2.0, 4.0]))
                self.assertAlmostEqual(x[2], 1.0)

                # Switching to reuse must not trust factors from a mutable call.
                A[2, 2] = 8.0
                x = solver.solve(A, matrix([1.0, 2.0, 8.0]), reuse=True)
                self.assertAlmostEqual(x[2], 1.0)

    def test_singular_then_valid(self):
        """
        A failed factorization must not leave a stale one behind.
        """
        for cls in (KLUSolver, UMFPACKSolver):
            with self.subTest(solver=cls.__name__):
                solver = cls()
                good, singular = make_A(), make_A(values=(4.0, 1.0, 1.0, 3.0, 0.0))
                x0 = solver.solve(good, matrix([1.0, 2.0, 3.0]), reuse=True).copy()

                for _ in range(2):
                    self.assertTrue(np.isnan(solver.solve(singular, matrix([1.0, 2.0, 3.0]), reuse=True)).all())

                np.testing.assert_array_equal(solver.solve(good, matrix([1.0, 2.0, 3.0]), reuse=True), x0)

    def test_changed_pattern_without_flag(self):
        """
        UMFPACK rejects the outdated symbolic factorization, and ``solve`` recovers.

        KLU is not tested because KVXOPT does not check the pattern.
        """
        solver = UMFPACKSolver()
        solver.solve(make_A(), matrix([1.0, 2.0, 3.0]), reuse=True)
        A = make_A(rows=(0, 2, 0, 1, 2))
        expected = np.linalg.solve(np.array(matrix(A)), [3.0, 2.0, 1.0])

        for _ in range(2):
            np.testing.assert_allclose(solver.solve(A, matrix([3.0, 2.0, 1.0]), reuse=True), expected, rtol=1e-12)

    def test_superlu(self):
        """SciPy must refresh LU on matrix replacement even without a new Jacobian."""
        solver = SpSolve()
        A = make_A()
        b = matrix([1.0, 2.0, 3.0])
        solver.solve(A, b, reuse=True)
        lu = solver.lu
        solver.solve(A, b, reuse=True)
        self.assertIs(lu, solver.lu)
        solver.new_A = True
        solver.solve(A, b, reuse=True)
        self.assertIsNot(lu, solver.lu)
        x = solver.solve(make_A(values=(4., 1., 1., 3., 3.)), b, reuse=True)
        self.assertAlmostEqual(x[2], 1.0)
        solver.clear()
        self.assertIsNone(solver.lu)
        self.assertIsNone(solver.A)
        self.assertAlmostEqual(solver.solve(A, b, reuse=True)[2], 1.5)


if __name__ == '__main__':
    unittest.main()
