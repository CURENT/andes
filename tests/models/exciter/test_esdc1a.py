"""
Tests for the ESDC1A exciter model.
"""

import unittest

import numpy as np

import andes
from andes.utils.paths import get_case


class TestESDC1A(unittest.TestCase):
    """
    Tests for the ESDC1A exciter model.
    """

    def setUp(self):
        self.ss = andes.load(
            get_case('ieee14/ieee14_esdc1a.xlsx'),
            no_output=True,
            default_config=True,
        )

    def test_limiter_uses_model_limits(self):
        """
        Test that the anti-windup limiter of ``LA`` reads ``VRU`` and ``VRL``
        of ESDC1A.

        ESDC1A replaces the ``VRU`` and ``VRL`` services of ESDC2A. The limiter
        must not keep the replaced ones, which are never evaluated.
        """
        exc = self.ss.ESDC1A

        self.assertIs(exc.LA.lim.upper, exc.VRU)
        self.assertIs(exc.LA.lim.lower, exc.VRL)

    def test_init(self):
        """
        Test ESDC1A initialization with ``VRMAX`` and ``VRMIN`` as the limits.
        """
        ss = self.ss
        ss.PFlow.run()
        ss.TDS.init()

        self.assertTrue(ss.TDS.initialized, "ESDC1A init failed")
        self.assertTrue(ss.TDS.test_ok, "ESDC1A does not start at steady state")

        np.testing.assert_almost_equal(ss.ESDC1A.LA.lim.upper.v, ss.ESDC1A.VRMAX.v)
        np.testing.assert_almost_equal(ss.ESDC1A.LA.lim.lower.v, ss.ESDC1A.VRMIN.v)

    def test_tds(self):
        """
        Test that TDS runs through the line trip of the case.
        """
        ss = self.ss
        ss.PFlow.run()
        ss.TDS.config.tf = 2.0
        ss.TDS.run()

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")
