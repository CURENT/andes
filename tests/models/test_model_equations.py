"""
Tests for equations of EXST1, PVD1, REGF3 and the induction motors.
"""

import unittest

import numpy as np

import andes
from andes.utils.paths import get_case


def algebraic_rhs(mdl, var):
    """Value that the equation of an algebraic variable gives for that variable."""
    mdl.get_inputs(refresh=True)
    var.v[:] = 0
    var.e[:] = 0
    mdl.g_update()
    return var.e.copy()


class TestEXST1(unittest.TestCase):
    """The output of EXST1 stays between v * VRMIN and v * VRMAX, both less KC * XadIfd."""

    def test_output_limits(self):
        ss = andes.load(get_case('kundur/kundur_exst1.xlsx'),
                        no_output=True, default_config=True)
        ss.PFlow.run()
        ss.TDS.init()

        exc = ss.EXST1
        self.assertGreater(exc.n, 0)

        # initial values
        drop = exc.KC.v * exc.XadIfd.v
        np.testing.assert_allclose(exc.vfmax.v, exc.v.v * exc.VRMAX.v - drop, atol=1e-6)
        np.testing.assert_allclose(exc.vfmin.v, exc.v.v * exc.VRMIN.v - drop, atol=1e-6)

        # a voltage dip with a high field current
        exc.v.v[:] = 0.5
        exc.XadIfd.v[:] = 2
        upper = 0.5 * exc.VRMAX.v - 2 * exc.KC.v
        lower = 0.5 * exc.VRMIN.v - 2 * exc.KC.v
        for bound, expected in ((exc.vfmax, upper), (exc.vfmin, lower)):
            bound.v[:] = algebraic_rhs(exc, bound)
            np.testing.assert_allclose(bound.v, expected)

        # regulator output above, between and below the limits
        for regulator, expected in ((10, upper), (1, np.ones(exc.n)), (-10, lower)):
            exc.LR_y.v[:] = regulator
            exc.HLR.check_var()
            with self.subTest(regulator=regulator):
                np.testing.assert_allclose(algebraic_rhs(exc, exc.vout), expected)


class TestPVD1(unittest.TestCase):
    """Volt-var droop of PVD1."""

    def test_volt_var_droop(self):
        ss = andes.load(get_case('ieee14/ieee14_pvd1.json'),
                        no_output=True, default_config=True)
        ss.PFlow.run()
        ss.TDS.init()

        pvd = ss.PVD1
        # thresholds for a device without initial reactive power
        pvd.Vql.v[:] = pvd.v0.v + pvd.qmx.v / pvd.dqdv.v
        pvd.Vqu.v[:] = pvd.v1.v + pvd.qmn.v / pvd.dqdv.v

        # voltage and the share of `qmx` or `qmn` expected there
        points = [
            (pvd.Vql.v - 0.01, pvd.qmx.v),
            (0.5 * (pvd.Vql.v + pvd.v0.v), 0.5 * pvd.qmx.v),
            (pvd.v0.v - 1e-6, 0 * pvd.qmx.v),
            (0.5 * (pvd.v0.v + pvd.v1.v), 0 * pvd.qmx.v),
            (pvd.v1.v + 1e-6, 0 * pvd.qmx.v),
            (0.5 * (pvd.v1.v + pvd.Vqu.v), 0.5 * pvd.qmn.v),
            (pvd.Vqu.v + 0.01, pvd.qmn.v),
        ]
        for vcomp, expected in points:
            pvd.Vcomp.v[:] = vcomp
            pvd.VQ1.check_var()
            pvd.VQ2.check_var()
            with self.subTest(vcomp=vcomp[0]):
                np.testing.assert_allclose(algebraic_rhs(pvd, pvd.Qdrp), expected, atol=1e-7)


class TestREGF3(unittest.TestCase):
    """Voltage gain of the virtual oscillator."""

    def test_kdvoc_gives_voltage_droop(self):
        ss = andes.load(get_case('ieee14/ieee14.raw'), setup=False,
                        no_output=True, default_config=True)
        for bus, gen, wdrp, qdrp in ((2, 2, 0.033, 0.045), (3, 3, 0.05, 0.1), (6, 4, 0.033, 0)):
            ss.add('REGF3', dict(idx=f'REGF3_{gen}', bus=bus, gen=gen, wdrp=wdrp, Qdrp=qdrp))
        ss.setup()
        ss.PFlow.run()
        ss.TDS.init()

        # the gain is infinite without a droop, so zero is replaced by the default
        regf = ss.REGF3
        np.testing.assert_allclose(regf.Qdrp.v, [0.045, 0.1, 0.045])

        # Steady state with a reactive power error of 1 p.u. and a voltage reference
        # of 1: the voltage must be lower by `Qdrp`.
        regf.PIqlim_y.v[:] = 0
        regf.Qsen_y.v[:] = 1
        regf.Vref.v[:] = 1
        regf.vref2.v[:] = 1 - regf.Qdrp.v
        np.testing.assert_allclose(algebraic_rhs(regf, regf.derv), 0, atol=1e-8)


class TestMotor(unittest.TestCase):
    """Load torque of the induction motors."""

    def test_load_torque(self):
        c1, c2, c3 = 0.1, 0.02, 0.5
        ss = andes.load(get_case('ieee14/ieee14.raw'), setup=False,
                        no_output=True, default_config=True)
        for name in ('Motor3', 'Motor5'):
            ss.add(name, dict(idx=name, bus=4, c1=c1, c2=c2, c3=c3))
        ss.setup()
        ss.PFlow.init()

        for name in ('Motor3', 'Motor5'):
            motor = ss.models[name]
            # the motor starts at a slip of 1
            np.testing.assert_allclose(motor.tm.v, c1)
            for slip in (0.0, 0.5, 1.0):
                motor.slip.v[:] = slip
                speed = 1 - slip
                with self.subTest(model=name, slip=slip):
                    np.testing.assert_allclose(algebraic_rhs(motor, motor.tm),
                                               c1 + c2 * speed + c3 * speed ** 2)


if __name__ == '__main__':
    unittest.main()
