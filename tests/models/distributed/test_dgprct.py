"""
Tests for the trip timers of the distributed generator protection models.
"""

import unittest

import andes
from andes.utils.paths import get_case


class TestTripTimers(unittest.TestCase):
    """
    A device trips when its input stays in a range for the stand time of that range.
    """

    def run_to(self, ss, tf):
        ss.TDS.config.no_tqdm = 1
        ss.TDS.config.tstep = 1 / 128
        ss.TDS.config.tf = tf
        ss.TDS.run()
        self.assertEqual(ss.exit_code, 0)

    def test_undervoltage(self):
        """
        A voltage of 0.3 p.u. lies in ``(vl4, vl3)``, where ``Tvl3`` is 0.16 s.
        """
        ss = andes.load(get_case('ieee14/ieee14_dgprctext.xlsx'),
                        no_output=True, default_config=True)
        ss.PFlow.run()
        self.run_to(ss, 0.25)
        ss.DGPRCTExt.set('v', 'DGPRCTExt_1', 0.3)
        self.run_to(ss, 0.5)

        lock = ss.TDS.get_timeseries(ss.DGPRCTExt.lock)['DGPRCTExt_1']
        self.assertAlmostEqual(lock.gt(0.5).idxmax() - 0.25, 0.16, delta=0.01)

    def test_overfrequency(self):
        """
        Two load trips raise the frequency above ``fu2``, where ``Tfu2`` is 0.5 s.
        """
        ss = andes.load(get_case('ieee14/ieee14_dgprct1.xlsx'),
                        setup=False, no_output=True, default_config=True)
        for name, value in (('Ven', 0), ('fu1', 60.1), ('fu2', 60.2), ('Tfu2', 0.5)):
            ss.DGPRCT1.set(name, 'DGPRCT1_1', value, base='device')
        for idx in ('PQ_2', 'PQ_3'):
            ss.add('Toggle', model='PQ', dev=idx, t=0.25)
        ss.setup()
        ss.PFlow.run()
        self.run_to(ss, 1.5)

        freq = ss.TDS.get_timeseries(ss.DGPRCT1.fHz)['DGPRCT1_1']
        lock = ss.TDS.get_timeseries(ss.DGPRCT1.lock)['DGPRCT1_1']
        self.assertAlmostEqual(lock.gt(0.5).idxmax() - freq.gt(60.2).idxmax(), 0.5,
                               delta=0.01)


if __name__ == '__main__':
    unittest.main()
