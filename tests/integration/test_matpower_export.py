"""
Tests for exporting ANDES systems to MATPOWER cases.
"""

import unittest

import numpy as np

import andes
from andes.io.matpower import mpc2system, system2mpc
from andes.utils.paths import get_case


def reimport(ss):
    """Export to MATPOWER, import the result, and solve it."""
    out = andes.System(default_config=True, no_output=True)
    mpc2system(system2mpc(ss), out)
    out.setup()
    out.PFlow.run()
    return out


class TestMATPOWERExport(unittest.TestCase):

    def _build(self, idx=(1, 2, 3)):
        ss = andes.System(default_config=True, no_output=True)
        i, j, k = idx
        for bus in idx:
            ss.add('Bus', idx=bus, name=f'Bus {bus}', Vn=110.0)
        ss.add('Slack', idx=1, bus=i, Vn=110.0)
        # two online loads and an offline one at the same bus
        for n, (p0, u) in enumerate(((0.3, 1), (0.2, 1), (9.0, 0))):
            ss.add('PQ', idx=n, bus=j, Vn=110.0, p0=p0, q0=0.1, u=u)
        for n, (b, u) in enumerate(((0.1, 1), (0.05, 1), (9.0, 0))):
            ss.add('Shunt', idx=n, bus=k, Vn=110.0, g=0.01, b=b, u=u)
        ss.add('ShuntSw', idx=10, bus=k, Vn=110.0, b=0.03)
        ends = dict(Vn1=110.0, Vn2=110.0, r=0.01, x=0.1, b=0.04)
        ss.add('Line', idx=1, bus1=i, bus2=j, g=0.02, g1=0.01, b1=-0.2, g2=0.03, b2=0.3,
               trans=1, tap=0.95, phi=0.05, **ends)
        ss.add('Line', idx=2, bus1=j, bus2=k, **ends)
        ss.add('Line', idx=3, bus1=i, bus2=k, b1=5.0, b2=5.0, u=0, **ends)
        ss.setup()
        ss.PFlow.run()
        self.assertTrue(ss.PFlow.converged)
        return ss

    def test_same_power_flow(self):
        for idx in ((1, 2, 3), (0, 1, 2), ('a', 'b', 'c')):
            with self.subTest(idx=idx):
                ss = self._build(idx)
                out = reimport(ss)
                self.assertTrue(out.PFlow.converged)
                self.assertEqual(list(out.Bus.idx.v), [1, 2, 3])
                np.testing.assert_allclose(out.Bus.v.v, ss.Bus.v.v, atol=1e-7)
                np.testing.assert_allclose(out.Bus.a.v, ss.Bus.a.v, atol=1e-7)

    def test_cases(self):
        """nordic44 has line shunts. Both cases have several loads at some buses."""
        for case in ('nordic44/N44_BC.raw', 'npcc/npcc.raw'):
            with self.subTest(case=case):
                ss = andes.load(get_case(case), no_output=True, default_config=True)
                ss.PFlow.run()
                out = reimport(ss)
                self.assertTrue(out.PFlow.converged)
                np.testing.assert_allclose(out.Bus.v.v, ss.Bus.v.v, atol=1e-6)

    def test_switched_shunt_before_power_flow(self):
        ss = andes.System(default_config=True, no_output=True)
        ss.add('Bus', idx=1)
        ss.add('Bus', idx=2)
        ss.add('Slack', idx=1, bus=1)
        ss.add('Line', idx=1, bus1=1, bus2=2, x=0.1)
        ss.add('ShuntSw', idx=1, bus=2, b=0.1, bs=[0.05], gs=[0.01], ns=[3])
        ss.setup()

        bus = system2mpc(ss)['bus']
        np.testing.assert_allclose(bus[1, 4:6], [2.0, 10.0])
        self.assertIs(ss.ShuntSw.geff.sel, ss.ShuntSw.beff.sel)

    def test_isolation_after_line_status_change(self):
        ss = self._build()
        ss.Line.set_status(2, 0)
        self.assertEqual(system2mpc(ss)['bus'][2, 1], 4)
        ss.Line.set_status(2, 1)
        self.assertEqual(system2mpc(ss)['bus'][2, 1], 1)

    def test_islanded_bus_is_isolated(self):
        ss = andes.load(get_case('ieee14/ieee14_island.xlsx'), no_output=True, default_config=True)
        bus_type = system2mpc(ss)['bus'][:, 1]
        np.testing.assert_array_equal(np.where(bus_type == 4)[0], sorted(ss.Bus.islanded_buses))

    def test_warn_devices_not_exported(self):
        ss = andes.load(get_case('ieee14/ieee14_jumper.xlsx'), no_output=True, default_config=True)
        with self.assertLogs('andes.io.matpower', level='WARNING') as log:
            system2mpc(ss)
        self.assertIn('Jumper (1)', log.output[0])


if __name__ == '__main__':
    unittest.main()
