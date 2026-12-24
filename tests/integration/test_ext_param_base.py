"""Per-unit conversion for parameters linked from another device."""

import unittest
from types import SimpleNamespace

import numpy as np

import andes
from andes.core import ExtParam
from andes.utils.paths import get_case


class TestExtParamBase(unittest.TestCase):

    def test_source_base_through_chained_links(self):
        ss = andes.System(default_config=True, no_output=True)
        for idx in (1, 2):
            ss.add('Bus', idx=idx)
        ss.add('Slack', idx=1, bus=1)
        ss.add('Line', idx=1, bus1=1, bus2=2, Sn=50.0, x=0.1)
        ss.add('Line', idx=2, bus1=1, bus2=2, Sn=200.0, x=0.3)
        for idx in (2, 1):
            ss.add('PQ', idx=idx, bus=2)

        ss.PQ.direct_x = ExtParam(model='Line', src='x', indexer=ss.PQ.idx, export=False)
        ss.PQ.group_x = ExtParam(model='ACLine', src='x', indexer=ss.PQ.idx, export=False)
        ss.PQ.nested = ExtParam(model='PQ', src='group_x', indexer=ss.PQ.idx, export=False)

        self.assertTrue(ss.setup())
        for param in (ss.PQ.direct_x, ss.PQ.group_x, ss.PQ.nested):
            with self.subTest(param=param.name):
                np.testing.assert_allclose(param.vin, [0.3, 0.1])
                np.testing.assert_allclose(param.pu_coeff, [0.5, 2.0])
                np.testing.assert_allclose(param.v, [0.15, 0.2])

        # The equation evaluator keeps references to the linked arrays.
        inputs = ss.PQ.get_inputs()
        ss.Line.Sn.v[0] = 100.0
        self.assertTrue(ss.calc_pu_coeff())
        for name in ('direct_x', 'group_x', 'nested'):
            np.testing.assert_allclose(inputs[name], [0.15, 0.1])
        np.testing.assert_allclose(ss.PQ.nested.pu_coeff, [0.5, 1.0])

    def test_recalculate_with_linked_rating(self):
        """Use the new generator rating on the first conversion and every repeat."""
        ss = andes.load(get_case('ieee14/ieee14_reecb1.json'), default_config=True, no_output=True)
        controller = ss.REECB1
        ss.REGCA1.set('Sn', controller.reg.v[0], 200.0)
        for _ in range(2):
            self.assertTrue(ss.calc_pu_coeff())
            self.assertEqual(controller.Sn.v[0], 200.0)
            self.assertEqual(controller.PMAX.pu_coeff[0], 2.0)

    def test_forward_reference_reports_unlinked_source(self):
        ss = andes.System(default_config=True, no_output=True)
        ss.PQ.nested = ExtParam(model='PQ', src='group_x', indexer=ss.PQ.idx, export=False)
        ss.PQ.group_x = ExtParam(model='ACLine', src='x', indexer=ss.PQ.idx, export=False)
        with self.assertLogs('andes.system.facade', level='ERROR') as log:
            self.assertFalse(ss.link_ext_param('PQ'))
        self.assertIn('PQ.group_x must be linked first', log.output[0])

    def test_invalid_unnamed_indexer(self):
        ss = andes.System(default_config=True, no_output=True)
        indexer = SimpleNamespace(v=['missing_line'])
        ss.PQ.line_x = ExtParam(model='ACLine', src='x', indexer=indexer, export=False)
        with self.assertLogs('andes.system.facade', level='ERROR') as log:
            self.assertFalse(ss.link_ext_param('PQ'))
        self.assertIn('missing_line', log.output[0])

    def test_repca1_line_base(self):
        """Equivalent line data on two ratings give the same monitored current."""
        currents = []
        for rating in (100.0, 50.0):
            ss = andes.load(get_case('ieee14/ieee14_reecb1.json'), setup=False,
                            default_config=True, no_output=True)
            controller = ss.REPCA1
            uid = ss.Line.idx2uid(controller.line.v[0])
            ss.Line.Sn.v[uid] = rating
            ss.Line.r.v[uid] = 0.01 * rating / 100
            ss.Line.x.v[uid] = 0.17615 * rating / 100
            self.assertTrue(ss.setup())
            np.testing.assert_allclose(controller.r.v, [0.01])
            np.testing.assert_allclose(controller.x.v, [0.17615])
            self.assertTrue(ss.PFlow.run())
            ss.TDS.init()
            self.assertTrue(ss.TDS.initialized)
            self.assertEqual(ss.exit_code, 0)
            currents.append(controller.Iline.v.copy())
        np.testing.assert_allclose(currents[0], currents[1])

    def test_coi_weights(self):
        """Equal inertia constants on unequal machine ratings give unequal weights."""
        ss = andes.load(get_case('kundur/kundur_coi.json'), setup=False,
                        default_config=True, no_output=True)
        ss.GENROU.Sn.v[0] *= 2
        self.assertTrue(ss.setup())
        for attr in ('v', 'vin', 'pu_coeff'):
            expected = ss.SynGen.get('M', ss.COI.SynGenIdx.v, attr=attr)
            np.testing.assert_allclose(getattr(ss.COI.M, attr), expected)
        self.assertTrue(ss.PFlow.run())
        ss.TDS.init()
        self.assertTrue(ss.TDS.initialized)
        self.assertEqual(ss.exit_code, 0)
        np.testing.assert_allclose(ss.COI.Mw.v, [2 / 3, 1 / 3, 0.5, 0.5])

    def test_optional_line_defaults(self):
        ss = andes.load(get_case('ieee14/ieee14_reecb1.json'), setup=False,
                        default_config=True, no_output=True)
        ss.REPCA1.line.v[0] = None
        self.assertTrue(ss.setup())
        np.testing.assert_equal(ss.REPCA1.r.v, [1.0])
        np.testing.assert_equal(ss.REPCA1.x.v, [1.0])

    def test_invalid_line_reported_once_per_link(self):
        ss = andes.load(get_case('ieee14/ieee14_reecb1.json'), setup=False,
                        default_config=True, no_output=True)
        line = ss.REPCA1.line.v[0]
        uid = ss.Line.idx2uid(line)
        ss.Line.Sn.v[uid] = 50.0
        ss.Line.x.v[uid] = 0.1
        ss.Line.self_x = ExtParam(model='__self__', src='x', export=False)
        ss.REPCA1.line.v[0] = 'missing_line'
        with self.assertLogs('andes.system.facade', level='ERROR') as log:
            self.assertFalse(ss.setup())
        for name in ('r', 'x'):
            self.assertEqual(sum(f'cannot retrieve <{name}>' in msg for msg in log.output), 1)

        # Failed links do not prevent conversion of independent parameters.
        self.assertAlmostEqual(ss.Line.self_x.v[uid], 0.2)
        with self.assertNoLogs('andes.system.facade', level='ERROR'):
            self.assertTrue(ss.calc_pu_coeff())
            self.assertAlmostEqual(ss.Line.self_x.v[uid], 0.2)

        ss.REPCA1.line.v[0] = line
        self.assertTrue(ss.link_ext_param('REPCA1'))
        self.assertAlmostEqual(ss.REPCA1.x.v[0], 0.2)
