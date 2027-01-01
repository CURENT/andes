import unittest

import numpy as np

from andes.core.block import (HVGate, LVGate, LagAWFreeze, LagAntiWindup, LagFreeze,
                              LagRate)
from andes.core.common import DummyValue
from andes.core.var import Algeb
from andes.core.block import PIDAWHardLimit, PIDController


class TestGates(unittest.TestCase):

    def setUp(self) -> None:
        self.n = 5
        self.u1 = DummyValue(0)
        self.u1.v = np.zeros(self.n)

        self.u2 = Algeb(tex_name='u2')
        self.u2.v = np.array([-2, -1, 0, 1, 2])

    def test_hvgate(self):
        """
        Test `andes.core.discrete.HVGate`
        """
        self.hv = HVGate(self.u1, self.u2)
        self.hv.lt.list2array(self.n)
        self.hv.lt.check_var()
        np.testing.assert_almost_equal(self.hv.lt.z0, np.array([1, 1, 1, 0, 0]))
        np.testing.assert_almost_equal(self.hv.lt.z1, np.array([0, 0, 0, 1, 1]))

    def test_lvgate(self):
        """
        Test `andes.core.discrete.LVGate`
        """

        self.lv = LVGate(self.u1, self.u2)
        self.lv.lt.list2array(self.n)
        self.lv.lt.check_var()
        np.testing.assert_almost_equal(self.lv.lt.z1, np.array([0, 0, 0, 1, 1]))
        np.testing.assert_almost_equal(self.lv.lt.z0, np.array([1, 1, 1, 0, 0]))


class TestLagConstant(unittest.TestCase):

    def setUp(self):
        self.u, self.freeze = Algeb(), Algeb()
        self.u.name, self.freeze.name = 'u', 'z'

    def check_steady_state(self, block):
        block.define()
        values = dict(u=2.0, z=0.0, L_y=1.5)  # steady state: y = K u / D
        self.assertEqual(eval(block.y.v_str, {}, values), 1.5)
        self.assertEqual(eval(block.y.e_str, {}, values), 0.0)

    def test_lag_freeze(self):
        self.check_steady_state(LagFreeze(
            u=self.u, T=1, K=3, D=4, freeze=self.freeze, name='L'))

    def test_lag_aw_freeze(self):
        self.check_steady_state(LagAWFreeze(
            u=self.u, T=1, K=3, D=4, freeze=self.freeze, lower=-9, upper=9, name='L'))

    def test_lag_rate(self):
        self.check_steady_state(LagRate(
            u=self.u, T=1, K=3, D=4, rate_lower=-9, rate_upper=9, name='L'))


class TestLagAntiWindup(unittest.TestCase):

    def test_set_limits_updates_limiter_and_registered_params(self):
        block = LagAntiWindup(u=Algeb(), T=1, K=1, lower=-1, upper=1)
        lower = DummyValue(-2)
        upper = DummyValue(2)

        block.set_limits(lower, upper)

        self.assertIs(block.lower, lower)
        self.assertIs(block.upper, upper)
        self.assertIs(block.lim.lower, lower)
        self.assertIs(block.lim.upper, upper)
        self.assertIs(block.lim.param_list[0], lower)
        self.assertIs(block.lim.param_list[1], upper)


class TestPIDWashout(unittest.TestCase):

    def test_derivative_time_constant_is_td(self):
        kd, Td = DummyValue(2), DummyValue(0.1)
        blocks = (PIDController(u=Algeb(), kp=1, ki=1, kd=kd, Td=Td, name='PID'),
                  PIDAWHardLimit(u=Algeb(), kp=1, ki=1, kd=kd, Td=Td, aw_lower=-1, aw_upper=1,
                                 lower=-1, upper=1, name='PID'))

        for block in blocks:
            self.assertIs(block.WO.K, kd)
            self.assertIs(block.WO.T, Td)
