"""Initialization ordering for the REGCP1 current limiter."""

import unittest

import numpy as np

import andes
from andes.utils.paths import get_case


class TestREGCP1InitOrder(unittest.TestCase):
    def test_attached_limiter_uses_refreshed_variable_bound(self):
        ss = andes.load(get_case('ieee14/ieee14_regcp1_nopll.json'),
                        no_output=True, default_config=True)
        model = ss.REGCP1
        self.assertGreater(model.n, 0)
        self.assertLess(model.calls.init_seq.index('LVPL_y'),
                        model.calls.init_seq.index('S0_y'))

        original_pass = model._run_init_pass
        original_check = model.S0.lim.check_var
        checked_bounds = []
        stale = -12345.0

        def stale_after_first_pass(kwargs, debug, eval_discrete=False):
            result = original_pass(kwargs, debug, eval_discrete)
            if not eval_discrete:
                model.LVPL_y.v[:] = stale
            return result

        def record_bound(*args, **kwargs):
            if kwargs.get('is_init'):
                checked_bounds.append(model.S0.lim.upper.v.copy())
            return original_check(*args, **kwargs)

        model._run_init_pass = stale_after_first_pass
        model.S0.lim.check_var = record_bound
        ss.PFlow.run()
        ss.TDS.init()

        self.assertTrue(checked_bounds)
        for bound in checked_bounds:
            self.assertFalse(np.any(bound == stale))
            np.testing.assert_allclose(bound, model.LVPL_y.v)
