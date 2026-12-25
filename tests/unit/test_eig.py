import unittest
from types import SimpleNamespace

import numpy as np

from andes.routines.eig import EIG
from andes.shared import matrix, sparse


class TestZeroTimeConstantLag(unittest.TestCase):
    """A lag driven by an algebraic signal in a feedback loop."""

    @staticmethod
    def reduce(t1=0., feedback=0., algebraic_z=False):
        # Order [v, y, z, u] lets z be either a zero-Tf state or an algebraic variable.
        n = 2 if algebraic_z else 3
        jac = sparse(matrix(np.array([
            [-1., 1., 0., 0.],          # 2 v' = y - v
            [0., 0., 1., 0.],           # y' = z
            [0., -1., -t1, 1.],         # 0 = u - y - t1*z
            [-3., 0., -feedback, -1.],  # 0 = -3*v - feedback*z - u
        ])))
        dae = SimpleNamespace(
            n=n, Tf=np.array([2., 1., 0.])[:n],
            x_name=['v', 'y', 'z'][:n], x_tex_name=['V', 'Y', 'Z'][:n],
            fx=jac[:n, :n], fy=jac[:n, n:],
            gx=jac[n:, :n], gy=jac[n:, n:],
        )
        eig = EIG(SimpleNamespace(dae=dae), config=None)
        eig.calc_As()
        return eig

    def test_static_gain(self):
        # y = u = -3*v, so the only mode is v' = -2*v.
        for algebraic_z in (False, True):
            with self.subTest(algebraic_z=algebraic_z):
                eig = self.reduce(algebraic_z=algebraic_z)
                np.testing.assert_allclose(np.array(eig.As), [[-2.]])
                np.testing.assert_array_equal(eig.x_name, ['v'])
                np.testing.assert_array_equal(eig.x_tex_name, ['V'])

    def test_first_order_lag(self):
        eig = self.reduce(t1=1.)
        np.testing.assert_allclose(np.array(eig.As), [[-0.5, 0.5], [-3., -1.]])

    def test_derivative_in_algebraic_feedback(self):
        eig = self.reduce(feedback=0.5)
        np.testing.assert_allclose(np.array(eig.As), [[-0.5, 0.5], [-6., -2.]])
