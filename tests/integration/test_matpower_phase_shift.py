"""
Tests for phase shifters in the MATPOWER parser.
"""

import unittest

import numpy as np

import andes
from andes.io.matpower import m2mpc, mpc2system
from andes.utils.paths import get_case


class TestMATPOWERPhaseShift(unittest.TestCase):
    """
    A branch with a tap ratio of 0 (meaning 1.0) keeps its phase shift.
    """

    def _system(self, ratio, angle):
        mpc = m2mpc(get_case('matpower/case14.m'))
        mpc['branch'][0, 8] = ratio
        mpc['branch'][0, 9] = angle
        ss = andes.System(default_config=True, no_output=True)
        mpc2system(mpc, ss)
        ss.setup()
        ss.PFlow.run()
        return ss

    def test_zero_ratio_with_angle(self):
        ss0 = self._system(0.0, 5.0)
        ss1 = self._system(1.0, 5.0)

        self.assertEqual(ss0.Line.trans.v[0], 1)
        self.assertAlmostEqual(ss0.Line.tap.v[0], 1.0)
        self.assertAlmostEqual(ss0.Line.phi.v[0], np.deg2rad(5.0))
        self.assertTrue(ss0.PFlow.converged)
        np.testing.assert_allclose(ss0.Bus.a.v, ss1.Bus.a.v, atol=1e-8)
        np.testing.assert_allclose(ss0.Bus.v.v, ss1.Bus.v.v, atol=1e-8)
