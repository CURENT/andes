"""
Tests for the EXAC2 exciter model.
"""

import json
import os
import tempfile
import unittest

import numpy as np

import andes
from andes.utils.paths import get_case


class TestEXAC2(unittest.TestCase):
    """
    Tests for the EXAC2 exciter model.

    The case is ``ieee14_exac1.json`` with its EXAC1 exciter replaced by an
    EXAC2 with ``KL != KH`` and ``VAMAX < VRMAX``.
    """

    def setUp(self):
        with open(get_case('ieee14/ieee14_exac1.json')) as f:
            data = json.load(f)

        exac2 = data.pop('EXAC1')[0]
        exac2.update({'KA': 400.0, 'TA': 0.02, 'VAMAX': 8.0, 'VAMIN': -8.0,
                      'KB': 25.0, 'VRMAX': 105.0, 'VRMIN': -95.0, 'TE': 0.6,
                      'KL': 10.0, 'KH': 1.0, 'KF': 0.03, 'KC': 0.28,
                      'KD': 0.35, 'VLR': 4.4})
        data['EXAC2'] = [exac2]
        data.pop('Toggler')

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            tmpfile = f.name

        try:
            self.ss = andes.load(tmpfile, no_output=True, default_config=True)
        finally:
            os.unlink(tmpfile)

    def test_init(self):
        """
        Test that EXAC2 starts at steady state when ``KL != KH``.

        With the integrator input ``VR - VFE`` at zero, the amplifier output is
        ``VA = VFE / KB + KH * VFE``.
        """
        ss = self.ss
        ss.PFlow.run()
        ss.TDS.init()

        self.assertTrue(ss.TDS.test_ok, "EXAC2 does not start at steady state")

        exc = ss.EXAC2
        np.testing.assert_almost_equal(exc.LA_y.v,
                                       exc.VFE.v / exc.KB.v + exc.KH.v * exc.VFE.v)

    def test_amplifier_limits(self):
        """
        Test that the amplifier output is limited by ``VAMAX``, not ``VRMAX``.

        A step of 0.1 pu on the voltage reference asks for ``VA = KA * 0.1``,
        which is above ``VAMAX`` and below ``VRMAX``.
        """
        ss = self.ss
        exc = ss.EXAC2

        self.assertIs(exc.LA.lim.upper, exc.VAMAX)
        self.assertIs(exc.LA.lim.lower, exc.VAMIN)

        ss.PFlow.run()
        ss.TDS.init()
        exc.vref0.v[:] += 0.1

        ss.TDS.config.tf = 0.1
        ss.TDS.run()

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")
        np.testing.assert_array_equal(exc.LA_lim.zu, 1)
        np.testing.assert_almost_equal(exc.LA_y.v, exc.VAMAX.v)
