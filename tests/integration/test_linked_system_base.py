"""
Tests for external parameters linked after per-unit conversion.
"""

import unittest

import numpy as np

import andes
from andes.core import ExtParam
from andes.utils.paths import get_case


class TestLinkedSystemBase(unittest.TestCase):

    def test_self_reference(self):
        ss = andes.System(default_config=True, no_output=True)
        ss.add('Bus', idx=1)
        ss.add('Bus', idx=2)
        ss.add('Slack', idx=1, bus=1)
        ss.add('Line', idx=1, bus1=1, bus2=2, Sn=50.0, x=0.1)
        ss.Line.xcopy = ExtParam(model='__self__', src='x', sys_base=True, export=False)
        self.assertTrue(ss.setup())
        np.testing.assert_allclose(ss.Line.xcopy.v, [0.2])

    def test_invalid_repca1_line(self):
        ss = andes.load(get_case('ieee14/ieee14_reecb1.json'), setup=False,
                        no_output=True, default_config=True)
        ss.REPCA1.line.v[0] = 'missing_line'
        with self.assertLogs('andes.system.facade', level='ERROR') as log:
            self.assertFalse(ss.setup())
        self.assertIn('missing_line', '\n'.join(log.output))
        self.assertEqual(ss.exit_code, 1)

    def test_repca1_line_impedance(self):
        """``REPCA1`` uses the same line impedance for any ``Sn`` of the line."""
        ss = andes.load(get_case('ieee14/ieee14_reecb1.json'), setup=False,
                        no_output=True, default_config=True)
        ss.Line.Sn.v = [50.0] * ss.Line.n
        ss.REPCA1.x_input = ExtParam(model='ACLine', src='x', indexer=ss.REPCA1.line, export=False)
        self.assertTrue(ss.setup())
        np.testing.assert_allclose(ss.REPCA1.x_input.v, ss.Line.get('x', ss.REPCA1.line.v, attr='vin'))
        for name in ('r', 'x'):
            np.testing.assert_allclose(getattr(ss.REPCA1, name).v,
                                       ss.Line.get(name, ss.REPCA1.line.v))

    def test_coi_weights(self):
        """``COI`` weights are proportional to the inertia in system base."""
        ss = andes.load(get_case('kundur/kundur_coi.xlsx'), setup=False,
                        no_output=True, default_config=True)
        ss.GENROU.Sn.v[0] = 2 * ss.GENROU.Sn.v[0]
        ss.setup()
        np.testing.assert_allclose(ss.COI.M.v, ss.GENROU.get('M', ss.COI.SynGenIdx.v))


if __name__ == '__main__':
    unittest.main()
