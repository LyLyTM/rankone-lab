import math
import unittest

import numpy as np

from rankone_lab.core import (
    Network, QCN, RankOneSolver, a_ee, a_full, adam_train,
    collective_dark_network, dark_site_network, excited_rel_error,
    flop_counts, full_liouvillian, gmres, inverse_map, ness_eig,
    ness_gmres_ee, ness_gmres_trace, ness_propagation, ness_rankone_ee,
    ness_rankone_full, ness_svd, ness_trace_row, observable_gradient,
    overlap_task, random_network, random_source, residual,
    site_source, smallest_singular, vec,
)


class TestRankOne(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.net = random_network(6, self.rng)
        self.rho0 = random_source(6, [0, 1], self.rng)

    def test_a_independent_of_source(self):
        other = random_source(6, [2, 3], self.rng)
        diff = a_full(self.net, self.rho0, 0.3) - a_full(self.net, other, 0.3)
        self.assertLess(np.max(np.abs(diff)), 1e-14)

    def test_rank_one_decomposition(self):
        gamma = 0.3
        L = full_liouvillian(self.net, self.rho0, gamma)
        A = a_full(self.net, self.rho0, gamma)
        d = 7
        rho0f = np.zeros((d, d), dtype=complex)
        rho0f[1:, 1:] = self.rho0
        P0 = np.zeros((d, d), dtype=complex)
        P0[0, 0] = 1.0
        rank1 = gamma * np.outer(vec(rho0f), vec(P0).conj())
        self.assertLess(np.max(np.abs(L - A - rank1)), 1e-14)
        # the update really is rank one
        s = np.linalg.svd(L - A, compute_uv=False)
        self.assertLess(s[1] / s[0], 1e-14)

    def test_all_solvers_agree_moderate_gamma(self):
        gamma = 0.1
        ref = ness_rankone_ee(self.net, self.rho0, gamma)
        for solver in (ness_rankone_full, ness_trace_row, ness_svd,
                       ness_eig, ness_gmres_trace, ness_gmres_ee):
            err = excited_rel_error(solver(self.net, self.rho0, gamma), ref)
            self.assertLess(err, 1e-12, solver.__name__)

    def test_residual_and_state_properties(self):
        gamma = 1e-9
        rho = ness_rankone_ee(self.net, self.rho0, gamma)
        self.assertLess(residual(self.net, self.rho0, gamma, rho), 1e-18)
        self.assertAlmostEqual(np.trace(rho).real, 1.0, places=14)
        self.assertGreaterEqual(np.linalg.eigvalsh(rho)[0], -1e-14)
        # vacuum coherences vanish (M1-M3)
        self.assertLess(np.max(np.abs(rho[0, 1:])), 1e-15)

    def test_stiffness_svd_fails_rankone_does_not(self):
        gamma = 1e-16
        ref = ness_rankone_ee(self.net, self.rho0, gamma)
        self.assertLess(
            excited_rel_error(ness_trace_row(self.net, self.rho0, gamma),
                              ref), 1e-12)
        self.assertGreater(
            excited_rel_error(ness_svd(self.net, self.rho0, gamma), ref),
            0.1)
        self.assertGreater(
            excited_rel_error(ness_eig(self.net, self.rho0, gamma), ref),
            1e-9)
        self.assertLess(
            excited_rel_error(ness_gmres_ee(self.net, self.rho0, gamma),
                              ref), 1e-12)

    def test_gmres_trace_fails_earlier(self):
        gamma = 1e-12
        ref = ness_rankone_ee(self.net, self.rho0, gamma)
        self.assertGreater(
            excited_rel_error(ness_gmres_trace(self.net, self.rho0, gamma),
                              ref), 1e-5)

    def test_propagation_converges(self):
        # gap ~0.09 here, so t=60 still leaves 1.7e-3 error; the
        # paper propagates to 200/gamma with no stationarity test
        gamma = 0.5
        ref = ness_rankone_ee(self.net, self.rho0, gamma)
        rho = ness_propagation(self.net, self.rho0, gamma,
                               t_end=300.0, h=0.05)
        self.assertLess(excited_rel_error(rho, ref), 1e-9)

    def test_cycle_time_identity(self):
        solver = RankOneSolver(self.net, [0, 1], gamma=1e-7)
        rho = solver.ness(self.rho0)
        ct = solver.cycle_time(self.rho0)
        self.assertAlmostEqual(ct, 1.0 / (1e-7 * rho[0, 0].real),
                               delta=ct * 1e-12)
        # dwell time Tr(G rho0) is gamma-independent
        g = solver.solve_g(self.rho0)
        self.assertGreater(np.trace(g).real, 0)

    def test_basis_recombination(self):
        solver = RankOneSolver(self.net, [0, 1], gamma=0.2)
        solver.build_basis()
        self.assertEqual(solver.n_solves, 4)
        for _ in range(20):
            rho0 = random_source(6, [0, 1], self.rng)
            a = solver.ness(rho0, use_basis=True)
            b = ness_rankone_ee(self.net, rho0, 0.2)
            self.assertLess(excited_rel_error(a, b), 1e-13)

    def test_observable_forms(self):
        solver = RankOneSolver(self.net, [0, 1], gamma=0.05)
        O = np.diag([0, 0, 1, 0, 0, 0]).astype(complex)
        forms, Y = solver.observable_forms([O])
        self.assertGreater(np.linalg.eigvalsh(Y)[0], 0)  # Y pos. def.
        for _ in range(10):
            rho0 = random_source(6, [0, 1], self.rng)
            rho = ness_rankone_ee(self.net, rho0, 0.05)
            direct = rho[3, 3].real
            via = solver.expectation(forms[0], Y, rho0)
            self.assertAlmostEqual(direct, via, places=13)

    def test_mixture_linearity(self):
        a = site_source(6, 0)
        b = site_source(6, 1)
        mix = 0.3 * a + 0.7 * b
        solver = RankOneSolver(self.net, [0, 1], gamma=0.4)
        g_mix = solver.solve_g(mix)
        g_lin = 0.3 * solver.solve_g(a) + 0.7 * solver.solve_g(b)
        self.assertLess(np.max(np.abs(g_mix - g_lin)), 1e-14)

    def test_inverse_map_roundtrip(self):
        gamma = 0.3
        rho = ness_rankone_ee(self.net, self.rho0, gamma)
        back = inverse_map(self.net, rho[1:, 1:], rho[0, 0].real, gamma)
        self.assertLess(np.max(np.abs(back - self.rho0)), 1e-12)

    def test_gradient_matches_finite_difference(self):
        O = np.diag([0, 0, 1, 0, 0, 0]).astype(complex)
        dH = np.zeros((6, 6), dtype=complex)
        dH[0, 2] = dH[2, 0] = 1.0
        g = observable_gradient(self.net, self.rho0, 0.5, O, dH)
        eps = 1e-6
        vals = []
        for s in (eps, -eps):
            net2 = Network(H=self.net.H + s * dH,
                           jumps_int=self.net.jumps_int,
                           exit_vecs=self.net.exit_vecs)
            rho = ness_rankone_ee(net2, self.rho0, 0.5)
            vals.append(rho[3, 3].real)
        self.assertAlmostEqual(g, (vals[0] - vals[1]) / (2 * eps),
                               places=8)

    def test_gmres_solves(self):
        rng = np.random.default_rng(3)
        A = rng.standard_normal((30, 30)) + 5 * np.eye(30)
        b = rng.standard_normal(30)
        x, relres, _ = gmres(A.astype(complex), b.astype(complex))
        self.assertLess(relres, 1e-13)
        self.assertLess(np.linalg.norm(x - np.linalg.solve(A, b)), 1e-10)


class TestDarkStates(unittest.TestCase):
    def test_trapped_site_makes_a_ee_singular(self):
        net = dark_site_network(4, coupling=0.0)
        self.assertLess(smallest_singular(a_ee(net)), 1e-14)

    def test_near_dark_conditioning(self):
        smins = [smallest_singular(a_ee(dark_site_network(4, coupling=c)))
                 for c in (1e-3, 1e-2, 1e-1)]
        self.assertLess(smins[0], smins[1])
        self.assertLess(smins[1], smins[2])

    def test_collective_dark_state(self):
        net = collective_dark_network()
        self.assertLess(smallest_singular(a_ee(net)), 1e-14)
        bright = collective_dark_network(splitting=0.5)
        self.assertGreater(smallest_singular(a_ee(bright)), 0.01)
        dephased = collective_dark_network(dephasing=0.5)
        self.assertGreater(smallest_singular(a_ee(dephased)), 0.01)

    def test_dark_source_never_exits(self):
        # source = dark antisymmetric state, weak brightening absent:
        # with a tiny splitting the dwell time explodes
        psi_dark = np.array([1, -1], dtype=complex) / math.sqrt(2)
        rho_dark = np.outer(psi_dark, psi_dark.conj())
        dwells = []
        for sp in (1.0, 0.1, 0.01):
            net = collective_dark_network(splitting=sp)
            solver = RankOneSolver(net, [0, 1], gamma=1.0)
            dwells.append(np.trace(solver.solve_g(rho_dark)).real)
        self.assertLess(dwells[0], dwells[1])
        self.assertLess(dwells[1], dwells[2])


class TestQCN(unittest.TestCase):
    def setUp(self):
        self.qcn = QCN(2, 4, 2)
        self.psis, self.labels, self.vp, self.vl = overlap_task(
            np.random.default_rng(1), 20, 200)
        self.theta = np.random.default_rng(2).normal(
            scale=0.5, size=len(self.qcn.pairs))

    def test_parameter_count(self):
        # 2-4-2: N=8, D=81, 30 free parameters (paper Sec. S5)
        self.assertEqual(self.qcn.n, 8)
        self.assertEqual(len(self.qcn.pairs), 30)

    def test_currents_normalised(self):
        P = self.qcn.currents(self.theta, self.psis)
        self.assertTrue(np.allclose(P.sum(axis=1), 1.0))
        self.assertTrue(np.all(P >= -1e-12))

    def test_exact_gradient(self):
        _, grad = self.qcn.cost_and_grad(self.theta, self.psis,
                                         self.labels)
        for k in range(0, len(self.theta), 5):
            e = np.zeros_like(self.theta)
            e[k] = 1e-6
            fd = (self.qcn.cost(self.theta + e, self.psis, self.labels)
                  - self.qcn.cost(self.theta - e, self.psis,
                                   self.labels)) / 2e-6
            self.assertAlmostEqual(grad[k], fd, places=7)

    def test_adam_learns(self):
        theta, hist = adam_train(self.qcn, self.theta, self.psis,
                                 self.labels, steps=200)
        self.assertLess(hist[-1], hist[0] - 0.03)
        self.assertGreater(self.qcn.accuracy(theta, self.vp, self.vl),
                           0.85)


class TestFlopModel(unittest.TestCase):
    def test_saturation_and_ratios(self):
        c16 = flop_counts(19, 4, 16)
        c_big = flop_counts(19, 4, 10000)
        # rank-one saturates at n_in^2 = 16 solves; null space is linear
        self.assertGreater(c_big["null_space"] / c_big["rank_one"], 100)
        self.assertEqual(c16["D"], 400)

    def test_sparse_gain_smaller(self):
        dense = flop_counts(19, 4, 100)
        sparse = flop_counts(19, 4, 100, sparse=True)
        self.assertLess(sparse["null_space"] / sparse["rank_one"],
                        dense["null_space"] / dense["rank_one"])


if __name__ == "__main__":
    unittest.main()
