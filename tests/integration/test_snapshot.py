"""
Test ANDES snapshot based on dill.
"""

import os
import unittest
from io import BytesIO

import numpy as np

import andes
from andes.utils.snapshot import load_ss, save_ss


class TestSnapshot(unittest.TestCase):
    """
    Test ANDES snapshot.
    """

    def test_restore_after_power_flow_before_tds(self):
        ss = andes.load(andes.get_case("smib/SMIB.json"),
                        no_output=True, default_config=True)
        ss.Slack.a0.v[:] = 0.125
        self.assertTrue(ss.PFlow.run())
        voltage = ss.Bus.v.v.copy()
        angle = ss.Slack.a.v.copy()
        np.testing.assert_allclose(angle, [0.125])

        with BytesIO() as snapshot:
            save_ss(snapshot, ss)
            snapshot.seek(0)
            restored = load_ss(snapshot)

        self.assertFalse(restored.TDS.initialized)
        self.assertTrue(np.shares_memory(restored.Bus.v.v, restored.dae.y))
        np.testing.assert_array_equal(restored.Bus.v.v, voltage)
        np.testing.assert_array_equal(restored.Slack.a.v, angle)

    def test_save_load_ss(self):
        """
        Test loading a snapshot and continuing the simulation
        """

        # --- save a snapshot ---
        ss = andes.run(andes.get_case("kundur/kundur_full.xlsx"),
                       no_output=True,
                       default_config=True,  # remove if outside tests
                       )

        ss.TDS.config.tf = 2.0
        ss.TDS.run()
        voltage = ss.Bus.v.v.copy()

        path = save_ss('kundur_full_2s.pkl', ss)

        # --- load a snapshot ---
        ss = load_ss(path)
        os.remove(path)
        np.testing.assert_array_equal(ss.Bus.v.v, voltage)

        # set a new simulation end time
        ss.TDS.config.tf = 3.0
        ss.TDS.run()

        np.testing.assert_almost_equal(ss.GENROU.omega.v,
                                       np.array([1.00524852, 1.00508697, 1.00423421, 1.0039603]),
                                       decimal=4)
