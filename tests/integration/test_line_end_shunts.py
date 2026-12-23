"""
Tests for the per-end shunts of ``Line`` and their import from PSS/E raw files.
"""

import unittest

import numpy as np

import andes
from andes.io.psse import _VERSION_CONFIGS, _parse_line
from andes.utils.paths import get_case


class TestLineEndShunts(unittest.TestCase):

    def _run(self, on_line):
        """Solve a two-bus case with shunts given on the line or on the buses."""
        ss = andes.System(default_config=True, no_output=True)
        for i in (1, 2):
            ss.add('Bus', idx=i, Vn=110.0)
        ss.add('Slack', idx=1, bus=1, Vn=110.0)
        ss.add('PQ', idx=1, bus=2, Vn=110.0, p0=0.5, q0=0.1)
        ends = dict(g1=0.02, b1=-0.3, g2=0.05, b2=0.4)
        ss.add('Line', idx=1, bus1=1, bus2=2, Vn1=110.0, Vn2=110.0,
               r=0.01, x=0.1, b=0.04, **(ends if on_line else {}))
        if not on_line:
            ss.add('Shunt', idx=1, bus=1, Vn=110.0, g=0.02, b=-0.3)
            ss.add('Shunt', idx=2, bus=2, Vn=110.0, g=0.05, b=0.4)
        ss.setup()
        ss.PFlow.run()
        self.assertTrue(ss.PFlow.converged)
        return ss

    def test_same_as_bus_shunts(self):
        s1, s2 = self._run(True), self._run(False)
        np.testing.assert_allclose(s1.Bus.v.v, s2.Bus.v.v, atol=1e-8)
        np.testing.assert_allclose(s1.Bus.a.v, s2.Bus.a.v, atol=1e-8)
        np.testing.assert_allclose([s1.Slack.p.v, s1.Slack.q.v],
                                   [s2.Slack.p.v, s2.Slack.q.v], atol=1e-6)

    def test_parse_v33_v34(self):
        for version in (33, 34):
            with self.subTest(version=version):
                cfg = _VERSION_CONFIGS[version]
                cols = cfg['branch_cols']
                row = [0.0] * 30
                for key, val in dict(bus1=1, bus2=2, r=0.01, x=0.1, u=1, gi=0.1,
                                     bi=-0.2, gj='', bj=0.4).items():
                    row[cols[key]] = val
                ss = andes.System(default_config=True, no_output=True)
                ss.add('Bus', idx=1, Vn=110.0)
                ss.add('Bus', idx=2, Vn=110.0)
                line = _parse_line({'branch': [row]}, ss, cfg)['Line'][0]
                self.assertEqual([line[k] for k in ('g1', 'b1', 'g2', 'b2')],
                                 [0.1, -0.2, 0.0, 0.4])

    def test_nordic44(self):
        """Compare with ``psse2mpc`` and ``runpf`` of MATPOWER 8.0.1-dev."""
        ss = andes.load(get_case('nordic44/N44_BC.raw'), no_output=True, default_config=True)
        ss.PFlow.run()
        self.assertTrue(ss.PFlow.converged)
        ref = {5101: 0.99353704, 5102: 0.99772178, 5501: 1.00894544, 5603: 1.03549377, 6001: 1.00178916}
        np.testing.assert_allclose(ss.Bus.get('v', list(ref)), list(ref.values()), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
