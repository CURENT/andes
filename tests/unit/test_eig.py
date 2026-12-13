import unittest
from types import SimpleNamespace

import numpy as np

from andes.routines.eig import EIG
from andes.shared import matrix, sparse


class TestZeroTimeConstantLag(unittest.TestCase):
    """A lag driven by an algebraic signal in a feedback loop."""

    @staticmethod
    def reduce(t1=0., feedback=0.):
        # 2 v' = y - v, 0 = u - y - t1*z, y' = z, 0 = -3*v - feedback*z - u
        dae = SimpleNamespace(
            n=3, Tf=np.array([2., 0., 1.]),
            x_name=['v', 'z', 'y'], x_tex_name=['V', 'Z', 'Y'],
            fx=sparse(matrix(np.array([[-1., 0., 1.], [0., -t1, -1.], [0., 1., 0.]]))),
            fy=sparse(matrix([0., 1., 0.])),
            gx=sparse(matrix([-3., -feedback, 0.], (1, 3))),
            gy=sparse(matrix(-1.)),
        )
        eig = EIG(SimpleNamespace(dae=dae), config=None)
        eig.calc_As()
        return eig

    def test_static_gain(self):
        # y = u = -3*v, so the only mode is v' = -2*v.
        eig = self.reduce()
        np.testing.assert_allclose(np.array(eig.As), [[-2.]])
        np.testing.assert_array_equal(eig.x_name, ['v'])
        np.testing.assert_array_equal(eig.x_tex_name, ['V'])

    def test_first_order_lag(self):
        eig = self.reduce(t1=1.)
        np.testing.assert_allclose(np.array(eig.As), [[-0.5, 0.5], [-3., -1.]])

    def test_derivative_in_algebraic_feedback(self):
        eig = self.reduce(feedback=0.5)
        np.testing.assert_allclose(np.array(eig.As), [[-0.5, 0.5], [-6., -2.]])
