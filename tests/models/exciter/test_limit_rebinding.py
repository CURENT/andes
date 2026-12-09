"""Checks for shared exciter limiter bound handling."""

import unittest
import warnings

import andes


class TestExciterLimitRebinding(unittest.TestCase):

    def test_rebinding_bound_invalidates_generated_init_order(self):
        ss = andes.System(no_undill=True, no_output=True, default_config=True)
        exc = ss.IEEEX1
        original = exc.get_md5()
        exc.calls.md5 = original
        self.assertNotIn('IEEEX1', ss.codegen._find_stale_models())

        exc.LA.set_limits(exc.VRTMIN, exc.VRMAX)
        self.assertNotEqual(exc.get_md5(), original)
        self.assertIn('IEEEX1', ss.codegen._find_stale_models())

        exc.LA.set_limits(exc.VRTMIN, exc.VRTMAX)
        self.assertEqual(exc.get_md5(), original)
        self.assertNotIn('IEEEX1', ss.codegen._find_stale_models())

    def test_inherited_models_warn_on_direct_bound_assignment(self):
        ss = andes.System(no_undill=True, no_output=True, default_config=True)
        for name in ('ESDC1A', 'EXAC2', 'IEEEX1'):
            block = getattr(ss, name).LA
            with self.subTest(model=name):
                with self.assertWarnsRegex(UserWarning, name + r'\.LA\.upper.*set_limits'):
                    setattr(block, 'upper', block.upper)
                with self.assertWarnsRegex(UserWarning, name + r'\.LA\.lower.*set_limits'):
                    setattr(block, 'lower', block.lower)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    block.set_limits(block.lower, block.upper)
                self.assertEqual(caught, [])

    def test_ieeex1_limiter_uses_voltage_dependent_limits(self):
        ss = andes.System(no_undill=True, no_output=True, default_config=True)
        exc = ss.IEEEX1

        self.assertIs(exc.LA.lim.upper, exc.VRTMAX)
        self.assertIs(exc.LA.lim.lower, exc.VRTMIN)
        self.assertIs(exc.LA.lim.param_list[0], exc.VRTMIN)
        self.assertIs(exc.LA.lim.param_list[1], exc.VRTMAX)
