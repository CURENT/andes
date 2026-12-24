"""
Tests for the ESAC1A exciter model.
"""

import os
import tempfile
import unittest

import numpy as np

import andes
from andes.utils.paths import get_case

# ESAC1A parameters in the order of the PSS/E dyr record, without lead-lag
ESAC1A_PARAMS = {'TR': 0.02, 'TB': 0.0, 'TC': 0.0, 'KA': 300.0, 'TA': 0.05,
                 'VAMAX': 15.0, 'VAMIN': -15.0, 'TE': 1.0, 'KF': 0.02,
                 'TF': 1.2, 'KC': 0.2, 'KD': 0.4, 'KE': 1.1, 'E1': 4.2,
                 'SE1': 0.1, 'E2': 5.6, 'SE2': 0.5, 'VRMAX': 9.0,
                 'VRMIN': -8.0}


def load_esac1a(**kwargs):
    """
    Load ``ieee14_esac1a.xlsx`` with `ESAC1A_PARAMS`, updated by ``kwargs``.
    """
    ss = andes.load(get_case('ieee14/ieee14_esac1a.xlsx'),
                    no_output=True, default_config=True)
    for name, value in {**ESAC1A_PARAMS, **kwargs}.items():
        ss.ESAC1A.set(name, 1, value, base='device')

    return ss


def esac1a_block_diagram(params, sat_a, sat_b, t, v, ifd, efd0, n_sub=20):
    """
    Integrate the ESAC1A block diagram for the terminal voltage ``v`` and the
    field current ``ifd`` at the times ``t``, from steady state at ``efd0``.

    The states are the sensed voltage ``vs``, the regulator output ``va``, the
    exciter voltage ``ve`` and the washout state ``vw``. Returns the field
    voltage.
    """
    TR, KA, TA, TE = (params[name] for name in ('TR', 'KA', 'TA', 'TE'))
    KF, TF, KC, KD, KE = (params[name] for name in ('KF', 'TF', 'KC', 'KD', 'KE'))

    def rectifier(ve, i):
        x = KC * i / ve
        if x <= 0.433:
            return 1 - 0.577 * x
        if x <= 0.75:
            return np.sqrt(0.75 - x ** 2)
        return 1.732 * (1 - x)

    def feedback(ve, i):
        return KE * ve + sat_b * max(ve - sat_a, 0) ** 2 + KD * i

    # `ve` that gives `efd0`, by bisection
    low, high = KC * ifd[0], 20.0
    for _ in range(100):
        ve = 0.5 * (low + high)
        if ve * rectifier(ve, ifd[0]) < efd0:
            low = ve
        else:
            high = ve

    vfe = feedback(ve, ifd[0])
    vref = v[0] + vfe / KA
    vs, va, vw = v[0], vfe, vfe
    efd = np.zeros_like(t)

    for k in range(len(t)):
        efd[k] = ve * rectifier(ve, ifd[k])

        if k == len(t) - 1:
            break

        # forward Euler steps with interpolated inputs
        h = (t[k + 1] - t[k]) / n_sub
        for n in range(n_sub):
            frac = (n + 0.5) / n_sub
            vfe = feedback(ve, ifd[k] + frac * (ifd[k + 1] - ifd[k]))
            vf = KF / TF * (vfe - vw)
            vr = np.clip(va, params['VRMIN'], params['VRMAX'])

            dva = (KA * (vref - vs - vf) - va) / TA
            vs += h * (v[k] + frac * (v[k + 1] - v[k]) - vs) / TR
            va = np.clip(va + h * dva, params['VAMIN'], params['VAMAX'])
            ve += h * (vr - vfe) / TE
            vw += h * (vfe - vw) / TF

    return efd


class TestESAC1A(unittest.TestCase):
    """
    Tests for the ESAC1A exciter model.
    """

    def test_dyr_columns(self):
        """
        Test that the columns of an ESAC1A dyr record go to their parameters.
        """
        with open(get_case('ieee14/ieee14.dyr')) as f:
            dyr = f.read()
        record = ' '.join(str(value) for value in ESAC1A_PARAMS.values())
        genrou = dyr[dyr.index("8 'GENROU'"):]
        genrou = genrou[:genrou.index('/') + 1]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.dyr', delete=False) as f:
            f.write(f"{genrou}\n8 'ESAC1A' 1 {record} /\n")
            tmpfile = f.name

        try:
            ss = andes.load(get_case('ieee14/ieee14.raw'), addfile=tmpfile,
                            no_output=True, default_config=True)
        finally:
            os.unlink(tmpfile)

        self.assertEqual(ss.ESAC1A.n, 1)
        for name, value in ESAC1A_PARAMS.items():
            with self.subTest(param=name):
                self.assertEqual(ss.ESAC1A.get(name, ss.ESAC1A.idx.v[0], attr='vin'), value)

    def test_block_diagram(self):
        """
        Test ESAC1A against its block diagram through the line trip of the case.

        The block diagram is integrated with the simulated terminal voltage and
        field current as the inputs.
        """
        ss = load_esac1a()
        ss.PFlow.run()
        ss.TDS.config.tf = 5
        ss.TDS.config.tstep = 1 / 120
        ss.TDS.config.fixt = 1
        ss.TDS.run()

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")

        exc = ss.ESAC1A
        t = np.array(ss.dae.ts.t)
        v, ifd, efd = (np.array(ss.dae.ts.y[:, var.a[0]])
                       for var in (exc.v, exc.XadIfd, exc.vout))
        efd_ref = esac1a_block_diagram(ESAC1A_PARAMS, exc.SAT_A.v[0], exc.SAT_B.v[0],
                                       t, v, ifd, efd[0])

        # the exciter must have moved for the comparison to mean anything
        self.assertGreater(np.max(np.abs(efd_ref - efd_ref[0])), 0.1)
        np.testing.assert_allclose(efd, efd_ref, atol=5e-3)

    def test_regulator_limits(self):
        """
        Test that the regulator output is limited by ``VRMAX``.

        A step of 0.1 pu on the voltage reference asks for ``VA = KA * 0.1``,
        which is above ``VAMAX``, and ``VRMAX`` is below ``VAMAX``. The regulator
        output is recovered from ``TE * dVE/dt = VR - VFE``.
        """
        ss = load_esac1a()
        ss.PFlow.run()
        ss.TDS.init()
        self.assertTrue(ss.TDS.test_ok, "ESAC1A does not start at steady state")

        exc = ss.ESAC1A
        exc.vref0.v[:] += 0.1
        ss.TDS.config.tf = 0.2
        ss.TDS.config.tstep = 1 / 120
        ss.TDS.config.fixt = 1
        ss.TDS.run()

        self.assertEqual(ss.exit_code, 0, "Exit code is not 0.")
        self.assertGreater(exc.LA_y.v[0], exc.VRMAX.v[0])

        t = np.array(ss.dae.ts.t)
        ve = np.array(ss.dae.ts.x[:, exc.INT_y.a[0]])
        vfe = np.array(ss.dae.ts.y[:, exc.VFE.a[0]])
        vr = exc.TE.v[0] * (ve[-1] - ve[-2]) / (t[-1] - t[-2]) + 0.5 * (vfe[-1] + vfe[-2])
        np.testing.assert_allclose(vr, exc.VRMAX.v[0], atol=1e-3)


if __name__ == '__main__':
    unittest.main()
