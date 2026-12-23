"""
Tests that the power flow does not depend on the bases of line and shunt data.
"""

import unittest

import numpy as np

import andes
from andes.core import ExtParam


def run_pflow(mva, Sn):
    """
    Solve one physical network given on system base ``mva`` with line and shunt
    data on device base ``Sn``. The data are on the system base if ``Sn`` is None.
    """
    ss = andes.System(default_config=True, no_output=True)
    ss.config.mva = mva
    kz = (mva if Sn is None else Sn) / 100.0  # data below are on 100 MVA
    base = {} if Sn is None else {'Sn': Sn}

    for i in (1, 2, 3):
        ss.add('Bus', idx=i, Vn=110.0)
    ss.add('Slack', idx=1, bus=1, Vn=110.0, v0=1.02)
    ss.add('PQ', idx=1, bus=2, Vn=110.0, p0=60.0 / mva, q0=20.0 / mva)
    ss.add('PQ', idx=2, bus=3, Vn=110.0, p0=40.0 / mva, q0=10.0 / mva)
    for i, (f, t) in enumerate(((1, 2), (2, 3), (1, 3))):
        ss.add('Line', idx=i, bus1=f, bus2=t, Vn1=110.0, Vn2=110.0,
               r=0.01 * kz, x=0.1 * kz, b=0.04 / kz, **base)
    ss.add('Shunt', idx=1, bus=2, Vn=110.0, g=0.01 / kz, b=0.15 / kz, **base)
    ss.add('ShuntSw', idx=2, bus=3, Vn=110.0, g=0.0, b=0.05 / kz, **base)
    ss.setup()
    ss.PFlow.run()
    return ss


class TestLineShuntSn(unittest.TestCase):

    def test_same_solution_on_any_base(self):
        ref = run_pflow(100.0, 100.0)
        self.assertTrue(ref.PFlow.converged)

        for mva in (1.0, 100.0, 1000.0):
            for Sn in (None, mva, 37.0):
                with self.subTest(mva=mva, Sn=Sn):
                    ss = run_pflow(mva, Sn)
                    self.assertTrue(ss.PFlow.converged)
                    np.testing.assert_allclose(ss.Bus.v.v, ref.Bus.v.v, atol=1e-5)
                    np.testing.assert_allclose(ss.Bus.a.v, ref.Bus.a.v, atol=1e-5)

    def test_missing_sn_is_system_base(self):
        ss = run_pflow(1000.0, None)
        for mdl in (ss.Line, ss.Shunt, ss.ShuntSw):
            np.testing.assert_array_equal(mdl.Sn.v, 1000.0)
            np.testing.assert_array_equal(mdl.Sn.vin, 1000.0)

    def test_linked_sn(self):
        """A parameter linked to a missing ``Sn`` gets the system base."""
        ss = andes.System(default_config=True, no_output=True)
        ss.config.mva = 1000.0
        ss.add('Bus', idx=1, Vn=110.0)
        ss.add('PQ', idx=1, bus=1, Vn=110.0)
        ss.add('Shunt', idx=1, bus=1, Vn=110.0, b=0.1)
        ss.PQ.Sn_shunt = ExtParam(model='Shunt', src='Sn', indexer=ss.PQ.idx)
        ss.setup()
        np.testing.assert_array_equal(ss.PQ.Sn_shunt.v, 1000.0)


if __name__ == '__main__':
    unittest.main()
