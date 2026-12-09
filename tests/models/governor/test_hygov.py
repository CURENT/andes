"""
Tests for the HYGOV turbine governor model.
"""

import json
import os
import tempfile
import unittest

import numpy as np

import andes
from andes.utils.paths import get_case

# HYGOV parameters in per unit of the turbine rating `Tn`
HYGOV_PARAMS = {'R': 0.05, 'r': 0.4, 'Tr': 5.0, 'Tf': 0.05, 'Tg': 0.5,
                'VELM': 0.2, 'GMAX': 1.0, 'GMIN': 0.0, 'Tw': 1.5, 'At': 1.2,
                'Dt': 0.5, 'qNL': 0.08}


def run_hygov(Tn, params, tf=5.0):
    """
    Run ``ieee14.json`` with the governor of GENROU_5 replaced by a HYGOV of
    rating ``Tn`` (MVA), and with load PQ_2 tripped at 1 s.

    Returns the system, the time, the speed of GENROU_5 and the HYGOV ``pout``.
    """
    with open(get_case('ieee14/ieee14.json')) as f:
        data = json.load(f)

    data['TGOV1'] = [row for row in data['TGOV1'] if row['syn'] != 'GENROU_5']
    data['HYGOV'] = [dict(idx='HYGOV_1', u=1.0, name='HYGOV_1', syn='GENROU_5',
                          Tn=Tn, **params)]
    data['Toggler'] = [dict(idx='Toggler_1', u=1.0, name='Toggler_1',
                            model='PQ', dev='PQ_2', t=1.0)]

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(data, f)
        tmpfile = f.name

    try:
        ss = andes.load(tmpfile, no_output=True, default_config=True)
    finally:
        os.unlink(tmpfile)

    ss.PFlow.run()
    ss.TDS.config.tf = tf
    ss.TDS.config.tstep = 1 / 120
    ss.TDS.config.fixt = 1
    ss.TDS.run()

    t = np.array(ss.dae.ts.t)
    omega = np.array(ss.dae.ts.x[:, ss.GENROU.omega.a[4]])
    pout = np.array(ss.dae.ts.y[:, ss.HYGOV.pout.a[0]])

    return ss, t, omega, pout


def hygov_block_diagram(params, t, omega, pout0):
    """
    Integrate the PSS/E HYGOV block diagram in per unit of the turbine rating
    for the speed ``omega`` at the times ``t``, from steady state at ``pout0``.

    The states are the filter output ``e``, the governor integrator ``x``, the
    gate ``g`` and the flow ``q``. No limit is modeled. Returns ``pout``.
    """
    R, r, Tr, Tf, Tg = (params[name] for name in ('R', 'r', 'Tr', 'Tf', 'Tg'))
    Tw, At, Dt, qNL = (params[name] for name in ('Tw', 'At', 'Dt', 'qNL'))

    q0 = pout0 / At + qNL
    nref = R * q0

    def derivative(state, wd):
        e, x, g, q = state
        c = x + e / r  # desired gate from (1 + s Tr) / (s r Tr)
        return np.array([(nref - wd - R * c - e) / Tf,
                         e / (r * Tr),
                         (c - g) / Tg,
                         (1 - (q / g) ** 2) / Tw])

    wd = omega - 1.0
    state = np.array([0.0, q0, q0, q0])
    pout = np.zeros_like(t)

    for k in range(len(t)):
        e, x, g, q = state
        pout[k] = At * (q / g) ** 2 * (q - qNL) - Dt * wd[k] * g

        if k == len(t) - 1 or t[k + 1] == t[k]:
            continue

        # classical Runge-Kutta step
        h = t[k + 1] - t[k]
        wd_mid = 0.5 * (wd[k] + wd[k + 1])
        k1 = derivative(state, wd[k])
        k2 = derivative(state + 0.5 * h * k1, wd_mid)
        k3 = derivative(state + 0.5 * h * k2, wd_mid)
        k4 = derivative(state + h * k3, wd[k + 1])
        state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    return pout


class TestHYGOV(unittest.TestCase):
    """
    Tests for the HYGOV turbine governor model.
    """

    def test_block_diagram(self):
        """
        Test HYGOV against the PSS/E block diagram for a turbine rating that
        differs from the system base.

        The block diagram is integrated in per unit of the turbine rating with
        the simulated speed as the input.
        """
        Tn = 50.0
        ss, t, omega, pout = run_hygov(Tn, HYGOV_PARAMS)
        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

        ratio = Tn / ss.config.mva
        pout_ref = hygov_block_diagram(HYGOV_PARAMS, t, omega, pout[0] / ratio) * ratio

        # the governor must have moved for the comparison to mean anything
        self.assertGreater(np.max(np.abs(pout_ref - pout_ref[0])), 0.01)
        np.testing.assert_allclose(pout, pout_ref, atol=1e-4)

    def test_rating_invariance(self):
        """
        Test that the same turbine given in per unit of two ratings has the
        same response.
        """
        scale = 4.0
        rebased = dict(HYGOV_PARAMS)
        for name in ('R', 'r', 'Tw'):
            rebased[name] = HYGOV_PARAMS[name] * scale
        for name in ('GMAX', 'GMIN', 'VELM', 'qNL'):
            rebased[name] = HYGOV_PARAMS[name] / scale

        _, _, omega1, pout1 = run_hygov(50.0, HYGOV_PARAMS)
        _, _, omega2, pout2 = run_hygov(50.0 * scale, rebased)

        np.testing.assert_allclose(omega1, omega2, atol=1e-6)
        np.testing.assert_allclose(pout1, pout2, atol=1e-6)

    def test_desired_gate_limits(self):
        """Gate position and velocity limits apply to the block output."""
        params = dict(HYGOV_PARAMS, VELM=0.01, GMIN=0.66)
        ss, t, _, _ = run_hygov(50.0, params, tf=3.0)
        self.assertEqual(ss.exit_code, 0)

        gate = np.array(ss.dae.ts.y[:, ss.HYGOV.dg.a[0]])
        rate_limit = ss.HYGOV.VELM.v[0]
        lower_limit = ss.HYGOV.GMIN.v[0]

        self.assertGreater(gate[0] - gate[-1], 0.001)
        self.assertGreaterEqual(np.min(gate), lower_limit - 1e-5)
        dt = np.diff(t)
        active = (dt > 1e-8) & (t[:-1] > 1.01)
        self.assertLessEqual(np.max(np.abs(np.diff(gate)[active] / dt[active])),
                             rate_limit + 1e-4)

    def test_zero_filter_time_constant(self):
        """The zero-time filter remains a direct feedthrough during TDS."""
        params = dict(HYGOV_PARAMS, Tf=0.0)
        ss, _, _, pout = run_hygov(50.0, params, tf=2.0)

        self.assertEqual(ss.exit_code, 0)
        self.assertTrue(ss.TDS.test_ok)
        self.assertTrue(np.isfinite(pout).all())
        np.testing.assert_allclose(ss.HYGOV.LG_y.v, ss.HYGOV.pd.v)
