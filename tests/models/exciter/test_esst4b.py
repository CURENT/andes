"""
Tests for the ESST4B exciter model.
"""

import unittest

import numpy as np

import andes
from andes.utils.paths import get_case


class TestESST4B(unittest.TestCase):
    """
    Tests for the ESST4B exciter model.
    """

    def setUp(self):
        self.ss = andes.load(
            get_case('ieee14/ieee14_esst4b.xlsx'),
            no_output=True,
            default_config=True,
        )

    def test_init_vb_at_limit(self):
        """
        Test ESST4B initialization with ``VBMAX`` below the supply ``VE * FEX_y``.

        ``VB`` stays at ``VBMAX``, which is not adjusted, and the inner loop
        output is ``vf0 / VBMAX``.
        """
        ss = self.ss
        exc = ss.ESST4B

        VBMAX = 3.0
        exc.set('VBMAX', 1, VBMAX, base='device')

        ss.PFlow.run()
        ss.TDS.init()

        self.assertTrue(np.all(exc.VB_x.v > VBMAX),
                        "Case must have VE * FEX_y above VBMAX")
        self.assertTrue(ss.TDS.test_ok, "ESST4B does not start at steady state")

        np.testing.assert_almost_equal(exc.VBMAX.v, VBMAX)
        np.testing.assert_almost_equal(exc.VB_y.v, VBMAX)
        np.testing.assert_almost_equal(exc.PI2_y.v, exc.vf0.v / VBMAX)

    def test_tds_vb_at_limit(self):
        """
        Test that TDS runs through the line trip of the case with ``VB`` at
        ``VBMAX``.
        """
        ss = self.ss
        ss.ESST4B.set('VBMAX', 1, 3.0, base='device')

        ss.PFlow.run()
        ss.TDS.config.tf = 2.0
        ss.TDS.run()

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")
