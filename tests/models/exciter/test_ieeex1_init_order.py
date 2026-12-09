"""Initialization order regression for voltage-dependent exciter limits."""

import unittest

import numpy as np

import andes
from andes.utils.paths import get_case


class TestIEEEX1InitOrder(unittest.TestCase):
    def test_limiter_recomputes_bound_after_first_pass(self):
        ss = andes.System(no_output=True, default_config=True)
        ss.config.warn_abnormal = 0
        with open(get_case('npcc/npcc.raw')) as raw, open(get_case('npcc/npcc_full.dyr')) as dyr:
            andes.io.psse.read(ss, raw)
            andes.io.psse.read_add(ss, dyr)
        ss.setup()
        ss.PFlow.run()

        exc = ss.IEEEX1
        self.assertGreater(exc.n, 0)
        original = exc._run_init_pass
        original_check = exc.LA.lim.check_var
        checked_bounds = []

        def record_bound(*args, **kwargs):
            if kwargs.get('is_init'):
                checked_bounds.append((exc.VRTMIN.v.copy(), exc.VRTMAX.v.copy(),
                                       (exc.VRMIN.v * exc.v.v).copy(),
                                       (exc.VRMAX.v * exc.v.v).copy()))
            return original_check(*args, **kwargs)

        def stale_after_first_pass(kwargs, debug, eval_discrete=False):
            result = original(kwargs, debug, eval_discrete)
            if not eval_discrete:
                exc.VRTMIN.v[:] = 0
                exc.VRTMAX.v[:] = 0
            return result

        exc._run_init_pass = stale_after_first_pass
        exc.LA.lim.check_var = record_bound
        ss.TDS.init()

        self.assertTrue(ss.TDS.test_ok)
        self.assertTrue(checked_bounds)
        for lower, upper, expected_lower, expected_upper in checked_bounds:
            np.testing.assert_allclose(lower, expected_lower)
            np.testing.assert_allclose(upper, expected_upper)
        np.testing.assert_allclose(exc.VRTMIN.v, exc.VRMIN.v * exc.v.v)
        np.testing.assert_allclose(exc.VRTMAX.v, exc.VRMAX.v * exc.v.v)
