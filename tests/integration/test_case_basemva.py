"""
Tests for reading MATPOWER and PSS/E cases whose system base is not 100 MVA.
"""

import os
import tempfile
import unittest

import numpy as np

import andes
from andes.io.matpower import m2mpc, mpc2system
from andes.utils.paths import get_case


def _run_pflow(mpc):
    ss = andes.System(default_config=True, no_output=True)
    mpc2system(mpc, ss)
    ss.setup()
    ss.PFlow.run()
    return ss


class TestMATPOWERBaseMVA(unittest.TestCase):
    """
    A case must give the same power flow for any ``baseMVA``.
    """

    def test_base_mva_not_100(self):
        mpc = m2mpc(get_case('matpower/case14.m'))
        ref = _run_pflow(mpc)

        # same physical system on a 1000 MVA base
        scale = 10.0
        mpc2 = m2mpc(get_case('matpower/case14.m'))
        mpc2['baseMVA'] = 100.0 * scale
        mpc2['branch'][:, 2] *= scale  # r
        mpc2['branch'][:, 3] *= scale  # x
        mpc2['branch'][:, 4] /= scale  # b
        ss = _run_pflow(mpc2)

        self.assertTrue(ref.PFlow.converged)
        self.assertTrue(ss.PFlow.converged)
        np.testing.assert_allclose(ss.Bus.v.v, ref.Bus.v.v, atol=1e-6)
        np.testing.assert_allclose(ss.Bus.a.v, ref.Bus.a.v, atol=1e-6)
        np.testing.assert_allclose(ss.Slack.p.v * ss.config.mva,
                                   ref.Slack.p.v * ref.config.mva, atol=1e-4)


class TestPSSEBaseMVA(unittest.TestCase):
    """
    Line data in a PSS/E raw file are in p.u. on SBASE.
    """

    def test_line_impedance_on_sbase(self):
        src = get_case('kundur/kundur.raw')
        with open(src) as f:
            lines = f.read().splitlines()
        first = lines[0].split(',')
        first[1] = ' 1000.0'
        lines[0] = ','.join(first)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'kundur_1000.raw')
            with open(path, 'w') as f:
                f.write('\n'.join(lines) + '\n')
            ss = andes.load(path, setup=True, no_output=True,
                            default_config=True)

        self.assertEqual(ss.config.mva, 1000.0)
        line = ss.Line.trans.v == 0
        self.assertTrue(line.any())
        np.testing.assert_allclose(ss.Line.r.v[line], ss.Line.r.vin[line])
        np.testing.assert_allclose(ss.Line.x.v[line], ss.Line.x.vin[line])
        np.testing.assert_allclose(ss.Line.b.v[line], ss.Line.b.vin[line])
