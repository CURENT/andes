"""Per-unit conversion for parameters linked from another device."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import andes
from andes.core import ExtParam, NumParam
from andes.utils.paths import get_case


class TestExtParamBase(unittest.TestCase):

    def test_source_base_through_chained_links(self):
        ss = andes.System(default_config=True, no_output=True)
        for idx in (1, 2):
            ss.add('Bus', idx=idx)
        ss.add('Slack', idx=1, bus=1)
        ss.add('Line', idx=1, bus1=1, bus2=2, Sn=50.0, x=0.1)
        ss.add('PQ', idx=1, bus=2)

        # Declare the consumer first to exercise dependency ordering.
        ss.PQ.nested = ExtParam(model='PQ', src='group_x', indexer=ss.PQ.idx, export=False)
        ss.PQ.group_x = ExtParam(model='ACLine', src='x', indexer=ss.PQ.idx, export=False)
        ss.PQ.direct_x = ExtParam(model='Line', src='x', indexer=ss.PQ.idx, export=False)
        ss.Line.self_x = ExtParam(model='__self__', src='x', export=False)

        self.assertTrue(ss.setup())
        params = (ss.Line.x, ss.PQ.direct_x, ss.PQ.group_x, ss.PQ.nested, ss.Line.self_x)
        for param in params:
            with self.subTest(param=param.name):
                np.testing.assert_allclose(param.vin, [0.1])
                np.testing.assert_allclose(param.pu_coeff, [2.0])
                np.testing.assert_allclose(param.v, [0.2])

        ss.Line.Sn.v[0] = 100.0
        self.assertIs(ss.calc_pu_coeff(), True)
        for param in params:
            with self.subTest(recalculated=param.name):
                np.testing.assert_allclose(param.vin, [0.1])
                np.testing.assert_allclose(param.pu_coeff, [1.0])
                np.testing.assert_allclose(param.v, [0.1])

    def test_group_depends_only_on_indexed_models(self):
        ss = andes.System(default_config=True, no_output=True)
        ss.Slack.forwarded = NumParam(default=0.125)
        # The index selects Slack alone. PV.forwarded depends on via_group,
        # so treating both StaticGen members as providers creates a false cycle.
        remote = ExtParam(model='__self__', src='bus', export=False)
        ss.PV.via_group = ExtParam(model='StaticGen', src='forwarded', indexer=remote, export=False)
        ss.PV.forwarded = ExtParam(model='PV', src='via_group', indexer=ss.PV.idx, export=False)
        ss.PV.remote = remote
        for idx in (1, 2):
            ss.add('Bus', idx=idx)
        ss.add('Slack', idx=2, bus=1)
        ss.add('PV', idx=1, bus=2)
        ss.add('Line', idx=1, bus1=1, bus2=2, x=0.1)

        self.assertTrue(ss.setup())
        np.testing.assert_allclose(ss.PV.forwarded.v, [0.125])

    def test_cycle_reports_blocked_parameters(self):
        ss = andes.System(default_config=True, no_output=True)
        ss.PQ.first = ExtParam(model='__self__', src='second', export=False)
        ss.PQ.second = ExtParam(model='__self__', src='first', export=False)
        with self.assertLogs('andes.system.facade', level='ERROR') as log:
            self.assertFalse(ss.link_ext_param('PQ'))
        self.assertIn('PQ.first', log.output[0])
        self.assertIn('PQ.second', log.output[0])

    def test_invalid_unnamed_indexer(self):
        ss = andes.System(default_config=True, no_output=True)
        indexer = SimpleNamespace(v=['missing_line'])
        ss.PQ.line_x = ExtParam(model='ACLine', src='x', indexer=indexer, export=False)
        with self.assertLogs('andes.system.facade', level='ERROR') as log:
            self.assertFalse(ss.link_ext_param('PQ'))
        self.assertIn('missing_line', log.output[0])

    def test_group_preserves_device_order_and_ratings(self):
        ss = andes.System(default_config=True, no_output=True)
        for idx in (1, 2):
            ss.add('Bus', idx=idx)
        ss.add('Slack', idx=1, bus=1)
        ss.add('Line', idx=1, bus1=1, bus2=2, Sn=50.0, x=0.1)
        ss.add('Line', idx=2, bus1=1, bus2=2, Sn=200.0, x=0.3)
        for idx in (2, 1):
            ss.add('PQ', idx=idx, bus=2)
        # An indexer only needs to supply values and need not be hashable.
        indexer = SimpleNamespace(v=ss.PQ.idx.v)
        ss.PQ.line_x = ExtParam(model='ACLine', src='x', indexer=indexer, export=False)

        self.assertTrue(ss.setup())
        # Dependency checks and all three reads share the same group lookup.
        with patch.object(ss.ACLine, 'idx2model', wraps=ss.ACLine.idx2model) as lookup:
            self.assertTrue(ss.link_ext_param('PQ'))
            lookup.assert_called_once()
        np.testing.assert_allclose(ss.PQ.line_x.vin, [0.3, 0.1])
        np.testing.assert_allclose(ss.PQ.line_x.pu_coeff, [0.5, 2.0])
        np.testing.assert_allclose(ss.PQ.line_x.v, [0.15, 0.2])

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

    def test_missing_line(self):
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
        ss.Line.Sn.v[uid] = 100.0
        self.assertTrue(ss.calc_pu_coeff())
        self.assertAlmostEqual(ss.REPCA1.x.v[0], 0.1)
