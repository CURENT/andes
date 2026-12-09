"""A variable service must see the discrete flag it reads at init."""

import unittest

import numpy as np

import andes
from andes.utils.paths import get_case


class TestREECA1InitOrder(unittest.TestCase):
    def test_voltage_dip_service_checks_its_flag(self):
        ss = andes.load(get_case('ieee14/ieee14_regcp1_nopll.json'),
                        no_output=True, default_config=True)
        model = ss.REECA1
        self.assertGreater(model.n, 0)
        ss.PFlow.run()

        # Put the bus below the dip threshold so the flag differs from its
        # default value. This deliberately creates an infeasible TDS start.
        model.Vdip.v[:] = 1.2
        model.Vup.v[:] = 1.3
        checks = []
        at_init = []
        original_check = model.Vcmp.check_var
        original_init = model.init

        def check(*args, **kwargs):
            checks.append(1)
            return original_check(*args, **kwargs)

        def capture_init(*args, **kwargs):
            original_init(*args, **kwargs)
            at_init.append((len(checks), model.Vcmp.zi.copy(), model.Volt_dip.v.copy()))

        model.Vcmp.check_var = check
        model.init = capture_init
        ss.TDS.init()

        self.assertTrue(at_init)
        count, flag, service = at_init[0]
        self.assertGreater(count, 0)
        np.testing.assert_array_equal(flag, [0])
        np.testing.assert_array_equal(service, 1 - flag)
