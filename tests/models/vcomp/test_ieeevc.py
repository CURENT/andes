"""
Tests for the initialization of exciters with an IEEEVC voltage compensator.
"""

import unittest

import numpy as np

import andes
from andes.utils.paths import get_case

# Exciter ``v`` and ``vref0`` after ``TDS.init()`` with ANDES 1.10.1.
V_REF_1_10_1 = {
    'ieee14/ieee14_ieeevc2.xlsx': {
        'ESST3A_2': (1.03, 1.1135997774),
        'ESST3A_3': (1.0428083764, 1.1247018937),
        'ESST3A_4': (1.03, 1.1179584746),
        'IEEET1_1': (1.0546092124, 1.3488847513),
    },
    'ieee14/ieee14_ieeevc.raw': {
        'EXST1_1': (1.03, 1.0694180825),
        'ESST3A_2': (1.03, 1.1135997774),
        'ESST3A_3': (1.01, 1.0918935173),
        'ESST3A_4': (1.03, 1.1179584746),
        'ESST3A_5': (1.0345095062, 1.1104874990),
    },
}


class TestIEEEVCInit(unittest.TestCase):
    """
    The exciter input ``v`` is the bus voltage plus the compensation of ``IEEEVC``.
    """

    def check(self, case, addfile=None):
        ss = andes.load(get_case(case),
                        addfile=get_case(addfile) if addfile else None,
                        setup=True, no_output=True, default_config=True)
        ss.PFlow.run()
        ss.TDS.init()

        self.assertEqual(ss.exit_code, 0)
        self.assertTrue(ss.TDS.test_ok)

        # ``v`` equals ``vbus`` plus ``vcomp`` of the compensator attached to the exciter
        vcomp = dict(zip(ss.IEEEVC.avr.v, ss.IEEEVC.vcomp.v))
        for mdl in ss.Exciter.models.values():
            expected = mdl.vbus.v + np.array([vcomp.get(idx, 0.0) for idx in mdl.idx.v])
            np.testing.assert_allclose(mdl.v.v, expected, atol=1e-10)

        # values of the 1.10.1 release
        values = {}
        for mdl in ss.Exciter.models.values():
            values.update({idx: (v, vref0) for idx, v, vref0
                           in zip(mdl.idx.v, mdl.v.v, mdl.vref0.v)})
        self.assertEqual(set(values), set(V_REF_1_10_1[case]))
        for idx, ref in V_REF_1_10_1[case].items():
            np.testing.assert_allclose(values[idx], ref, atol=1e-9, err_msg=idx)

    def test_xlsx(self):
        self.check('ieee14/ieee14_ieeevc2.xlsx')

    def test_psse(self):
        self.check('ieee14/ieee14_ieeevc.raw', 'ieee14/ieee14_ieeevc.dyr')


if __name__ == '__main__':
    unittest.main()
