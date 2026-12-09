"""Initialization ordering regressions for ESST1A."""

import unittest

import numpy as np

import andes
from andes.utils.paths import get_case


class TestESST1AInitOrder(unittest.TestCase):
    def test_gate_bound_is_ready_before_lead_lag(self):
        """The second gate input must be initialized before its consumer."""
        ss = andes.load(get_case('ieee14/ieee14_esst1a.xlsx'),
                        no_output=True, default_config=True)
        exc = ss.ESST1A
        idx = exc.idx.v[0]
        exc.set('UELc', idx, 2, base='device')
        exc.set('VIMAX', idx, 0.001, base='device')
        exc.vil.lim.allow_adjust = False
        exc.UEL0.v_numeric = lambda **kwargs: np.full(exc.n, 0.005)

        self.assertLess(exc.calls.init_seq.index('vil_y'),
                        exc.calls.init_seq.index('LL_x'))
        ss.PFlow.run()
        ss.TDS.init()

        expected = np.maximum(exc.UEL2.v, exc.vil_y.v)
        np.testing.assert_allclose(exc.HVG1_y.v, expected)
        np.testing.assert_allclose(exc.LL_x.v, expected)
        np.testing.assert_array_equal(exc.HVG1.lt.z1,
                                      np.less(exc.UEL2.v, exc.vil_y.v))

    def test_observable_gate_rechecks_after_state_limit(self):
        """A gate flag must use its Observable input from pass two."""
        ss = andes.load(get_case('ieee14/ieee14_esst1a.xlsx'),
                        no_output=True, default_config=True)
        exc = ss.ESST1A
        seq = exc.calls.init_seq
        self.assertLess(seq.index('HVG_y'), seq.index('WF_x'))

        # Force LA to clamp, moving HVG across the OEL selection threshold.
        # This operating point is intentionally infeasible; the test checks
        # initialization order and flag values, not TDS convergence.
        exc.set('VAMAX', 'ESST1A_1', 1.5, base='device')
        exc.LA.lim.allow_adjust = False
        exc.OEL0.v_numeric = lambda **kwargs: np.full(exc.n, 1.2)

        original = exc._run_init_pass

        def capture(kwargs, debug, eval_discrete=False):
            if eval_discrete:
                exc.LVG.lt.z1[:] = 0  # stale flag from the previous pass
            return original(kwargs, debug, eval_discrete)

        exc._run_init_pass = capture
        ss.PFlow.run()
        ss.TDS.init()

        np.testing.assert_array_equal(exc.LVG.lt.z1, [1])
        np.testing.assert_allclose(exc.LA_y.v, exc.VAMAX.v)
        np.testing.assert_allclose(exc.HVG_y.v, exc.vas.v)
        np.testing.assert_allclose(exc.LVG_y.v, exc.HVG_y.v)
        np.testing.assert_allclose(exc.WF_x.v, exc.LVG_y.v)
