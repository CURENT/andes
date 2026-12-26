"""Lifetime of the assembled Newton matrix and its numeric factors."""

import unittest
from unittest.mock import patch

import numpy as np

import andes
from andes.shared import sparse, spdiag


def make_system(method='trapezoid'):
    ss = andes.load(andes.get_case('kundur/kundur_full.json'), default_config=True, no_output=True)
    ss.PFlow.run()
    ss.TDS.config.method = method
    ss.TDS.config.no_tqdm = 1
    return ss


class TestTDSMatrix(unittest.TestCase):
    def test_matrix_inputs(self):
        """Each coefficient, a Jacobian refresh, and an in-place mass change invalidate Ac."""
        ss = make_system()
        tds = ss.TDS
        tds.init()
        first = tds._get_ac(0.01, 1)
        self.assertIs(first, tds._get_ac(0.01, 1))
        second = tds._get_ac(0.02, 1)
        self.assertIsNot(first, second)
        third = tds._get_ac(0.02, 0.04)
        self.assertIsNot(second, third)

        ss.j_update(ss.exist.pflow_tds)
        fourth = tds._get_ac(0.02, 0.04)
        self.assertIsNot(third, fourth)
        i = int(ss.GENROU.omega.a[0])
        ss.GENROU.set('M', ss.GENROU.idx.v[0], ss.GENROU.M.v[0] + 1)
        fifth = tds._get_ac(0.02, 0.04)
        self.assertAlmostEqual(fifth[i, i] - fourth[i, i], 1.0)

    def test_eig_regularization_preserves_jacobian(self):
        ss = make_system()
        gy = spdiag([1.0, 0.0])
        regularized = ss.EIG._regularize_dead_columns(gy)
        self.assertEqual(regularized[1, 1], 1.0)
        self.assertEqual(gy[1, 1], 0.0)

    def test_reinit(self):
        ss = make_system()
        tds = ss.TDS
        tds.config.tf = 0.1
        self.assertTrue(tds.run(no_summary=True))
        self.assertIs(tds.solver.worker.A, tds.Ac)
        self.assertIsNotNone(tds.solver.worker.N)
        tds.reinit()
        self.assertIsNone(tds.Ac)
        self.assertIsNone(tds.solver.worker.N)
        self.assertIsNone(tds.solver.worker.A)

    def test_reuse_across_steps(self):
        """Compare interleaved systems across a resume and the line trip at 2 s."""
        for method in ('trapezoid', 'backeuler', 'trap_adapt', 'qndf'):
            with self.subTest(method=method):
                cached = make_system(method)
                reference = make_system(method)
                worker = cached.TDS.solver.worker

                def assemble(alpha, gamma):
                    dae = reference.dae
                    return sparse([[reference.TDS.Teye - alpha * dae.fx, gamma * dae.gx],
                                   [-alpha * dae.fy, gamma * dae.gy]], 'd')

                with patch.object(reference.TDS, '_get_ac', assemble), \
                        patch('andes.routines.tds.sparse', wraps=sparse) as builds, \
                        patch.object(worker, '_numeric', wraps=worker._numeric) as numeric, \
                        patch.object(worker, '_solve', wraps=worker._solve) as solves:
                    for tf in (1.0, 2.5):
                        for ss in (cached, reference):
                            ss.TDS.config.tf = tf
                            self.assertTrue(ss.TDS.run(no_summary=True))

                self.assertLess(builds.call_count, solves.call_count)
                self.assertEqual(numeric.call_count, builds.call_count)
                if method in ('trapezoid', 'backeuler'):
                    self.assertLess(builds.call_count, len(cached.dae.ts.t) - 1)
                for name in ('t', 'x', 'y'):
                    np.testing.assert_array_equal(getattr(cached.dae.ts, name), getattr(reference.dae.ts, name))


class TestPFlowMatrix(unittest.TestCase):
    def test_dishonest_newton(self):
        """Use the same matrix until the next power-flow Jacobian update."""
        ss = andes.load(andes.get_case('kundur/kundur_full.json'), default_config=True, no_output=True)
        pf = ss.PFlow
        pf.config.method = 'dishonest'
        pf.config.n_factorize = 2
        worker = pf.solver.worker
        with patch.object(worker, '_numeric', wraps=worker._numeric) as numeric:
            self.assertTrue(pf.run())
            self.assertGreater(pf.niter, pf.config.n_factorize)
            self.assertEqual(numeric.call_count, pf.config.n_factorize)

    def test_external_jacobian_update(self):
        ss = andes.load(andes.get_case('kundur/kundur_full.json'), default_config=True, no_output=True)
        pf = ss.PFlow
        pf.config.method = 'dishonest'
        pf.config.n_factorize = 1
        pf.init()
        pf.nr_step()
        first = pf.A
        pf.niter = 1
        ss.j_update(pf.models)
        pf.nr_step()
        self.assertIsNot(pf.A, first)
