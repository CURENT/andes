import unittest

import numpy as np

import andes
from andes.utils.paths import get_case


class TestWTDTA1(unittest.TestCase):
    """
    Tests for the WTDTA1 wind turbine drive-train model.
    """

    def test_shaft_frequency(self):
        """
        The two masses on the shaft spring oscillate at ``Freq1`` in Hz.
        """
        ss = andes.load(get_case('ieee14/ieee14_wt3.xlsx'),
                        no_output=True, default_config=True)
        ss.PFlow.run()
        ss.TDS.init()

        dt = ss.WTDTA1
        self.assertGreater(dt.n, 0)
        self.assertTrue(np.all(np.array(dt.Freq1.v) > 0))
        omega = np.sqrt(dt.Kshaft.v * (1 / dt.Ht2.v + 1 / dt.Hg2.v))
        np.testing.assert_allclose(omega / (2 * np.pi), dt.Freq1.v)
