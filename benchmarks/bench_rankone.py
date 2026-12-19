"""Benchmarks for rankone-lab: 15 tables.

Run: PYTHONPATH=. python3 benchmarks/bench_rankone.py
"""

import math
import time

import numpy as np

from rankone_lab.core import (
    Network, QCN, RankOneSolver, a_ee, adam_train,
    collective_dark_network, dark_site_network, excited_rel_error,
    flop_counts, full_liouvillian, inverse_map, ness_eig,
    ness_gmres_ee, ness_gmres_trace, ness_propagation, ness_rankone_ee,
    ness_rankone_full, ness_svd, ness_trace_row, observable_gradient,
    overlap_task, random_network, random_source, residual, site_source,
    smallest_singular, steady_state_gap, trace_norm,
)


def med(x):
    return float(np.median(x))


def table1():
    print("== 1. All solvers agree at moderate gamma (20 nets, N=6, "
          "gamma=0.1) ==")
    rng = np.random.default_rng(10)
    solvers = [("rankone-full", ness_rankone_full),
               ("trace-row", ness_trace_row), ("svd", ness_svd),
               ("eig", ness_eig), ("gmres-trace", ness_gmres_trace),
               ("gmres-ee", ness_gmres_ee)]
    errs = {name: [] for name, _ in solvers}
    res = []
    for _ in range(20):
        net = random_network(6, rng)
        rho0 = random_source(6, [0, 1], rng)
        ref = ness_rankone_ee(net, rho0, 0.1)
        res.append(residual(net, rho0, 0.1, ref))
        for name, fn in solvers:
            errs[name].append(
                excited_rel_error(fn(net, rho0, 0.1), ref))
    for name, _ in solvers:
        print(f"  {name:14s} median {med(errs[name]):.2e}  "
              f"max {max(errs[name]):.2e}")
    print(f"  residual ||L rho_st|| max {max(res):.2e}")


def table2():
    print("== 2. Stiffness sweep gamma = s*||A_ee|| (6 nets, N=6; "
          "median excited-block rel. error) ==")
    rng = np.random.default_rng(11)
    nets = []
    for _ in range(6):
        net = random_network(6, rng)
        rho0 = random_source(6, [0, 1], rng)
        nets.append((net, rho0, np.linalg.norm(a_ee(net), 2)))
    print("  s          trace-row   svd         eig         "
          "gmres-tr    gmres-ee    rank1-full")
    for exp in range(0, -17, -2):
        s = 10.0 ** exp
        cols = {k: [] for k in range(6)}
        for net, rho0, norm in nets:
            gamma = s * norm
            ref = ness_rankone_ee(net, rho0, gamma)
            fns = [ness_trace_row, ness_svd, ness_eig, ness_gmres_trace,
                   ness_gmres_ee, ness_rankone_full]
            for k, fn in enumerate(fns):
                cols[k].append(excited_rel_error(fn(net, rho0, gamma),
                                                 ref))
        print(f"  1e{exp:<4d} " + "  ".join(
            f"{med(cols[k]):.2e}" for k in range(6)))


def table3():
    print("== 3. Absolute full-state error hides excited-block error "
          "(SVD) ==")
    rng = np.random.default_rng(12)
    net = random_network(6, rng)
    rho0 = random_source(6, [0, 1], rng)
    for gamma in [1e-8, 1e-12, 1e-14, 1e-15, 1e-16]:
        ref = ness_rankone_ee(net, rho0, gamma)
        rho = ness_svd(net, rho0, gamma)
        print(f"  gamma={gamma:.0e} excited weight "
              f"{1-ref[0,0].real:.2e}  abs err "
              f"{trace_norm(rho-ref):.2e}  excited rel err "
              f"{excited_rel_error(rho, ref):.2e}")


def table4():
    print("== 4. Vacuum population, dwell and cycle time vs gamma "
          "(+ LH2-like ring) ==")
    rng = np.random.default_rng(13)
    net = random_network(6, rng)
    rho0 = random_source(6, [0, 1], rng)
    solver = RankOneSolver(net, [0, 1], gamma=1.0)
    dwell = np.trace(solver.solve_g(rho0)).real
    print(f"  dwell Tr(G rho0) = {dwell:.4f} (gamma-independent)")
    for gamma in [1.0, 1e-2, 1e-6, 1e-12]:
        rho = ness_rankone_ee(net, rho0, gamma)
        p0 = rho[0, 0].real
        print(f"  gamma={gamma:.0e} p0={p0:.10f} cycle="
              f"{dwell + 1/gamma:.6g} 1/(gamma p0)={1/(gamma*p0):.6g} "
              f"excited weight={1-p0:.3e}")
    # LH2-like: ring of 9, dephasing 10/ps, gamma=14/s -> ratio 1.4e-12
    n = 9
    H = np.diag(rng.standard_normal(n) * 5).astype(complex)
    for i in range(n):
        H[i, (i + 1) % n] += 2.0
        H[(i + 1) % n, i] += 2.0
    jumps = []
    for i in range(n):
        V = np.zeros((n, n), dtype=complex)
        V[i, i] = math.sqrt(10.0)
        jumps.append(V)
    exits = []
    for i in range(n):
        w = np.zeros(n, dtype=complex)
        w[i] = math.sqrt(0.01)
        exits.append(w)
    w = np.zeros(n, dtype=complex)
    w[0] = math.sqrt(1.0)  # trap
    exits.append(w)
    lh2 = Network(H=H, jumps_int=jumps, exit_vecs=exits)
    norm = np.linalg.norm(a_ee(lh2), 2)
    gamma = 1.4e-12 * norm
    rho = ness_rankone_ee(lh2, site_source(n, 4), gamma)
    cond = np.diag(rho[1:, 1:]).real / (1 - rho[0, 0].real)
    print(f"  LH2-like ||A_ee||={norm:.1f} gamma={gamma:.2e} "
          f"p0={rho[0,0].real:.12f}")
    print("  conditional site populations:",
          " ".join(f"{c:.3f}" for c in cond))
    print(f"  SVD excited rel err at this gamma: "
          f"{excited_rel_error(ness_svd(lh2, site_source(n,4), gamma), rho):.2e}")


def table5():
    print("== 5. Many sources at D=400 (N=19, n_in=4): wall time ==")
    rng = np.random.default_rng(14)
    net = random_network(19, rng, sparse_ring=True)
    inputs = [0, 1, 2, 3]
    sources = [random_source(19, inputs, rng) for _ in range(10000)]
    solver = RankOneSolver(net, inputs, gamma=0.1)
    t0 = time.perf_counter()
    solver.build_basis()
    t_basis = time.perf_counter() - t0
    basis = np.array([solver.basis[(a, b)] for a in inputs
                      for b in inputs])
    for m in [1, 16, 100, 1000, 10000]:
        coeffs = np.array([[s[a, b] for a in inputs for b in inputs]
                           for s in sources[:m]])
        t0 = time.perf_counter()
        gs = np.einsum("mk,kij->mij", coeffs, basis)
        dens = np.trace(gs, axis1=1, axis2=2).real + 10.0
        _ = gs / dens[:, None, None]
        t_rec = time.perf_counter() - t0
        print(f"  sources={m:6d} rank-one total "
              f"{t_basis + t_rec:.4f}s (basis {t_basis:.4f}s + "
              f"recombine {t_rec:.4f}s)")
    for name, fn, m in [("trace-row", ness_trace_row, 20),
                        ("svd", ness_svd, 5)]:
        t0 = time.perf_counter()
        for s in sources[:m]:
            fn(net, s, 0.1)
        per = (time.perf_counter() - t0) / m
        print(f"  {name}: {per*1000:.1f} ms/source -> 10000 sources "
              f"~{per*10000:.1f}s (extrapolated)")


def table6():
    print("== 6. Cost vs system size, 40 sources (dense, this machine) ==")
    rng = np.random.default_rng(15)
    print("  N    D     rank-one 40 src   svd 40 src   speedup")
    for n in [6, 8, 12, 16]:
        net = random_network(n, rng, sparse_ring=True)
        inputs = [0, 1]
        sources = [random_source(n, inputs, rng, real=True)
                   for _ in range(40)]
        solver = RankOneSolver(net, inputs, gamma=1.0)
        t0 = time.perf_counter()
        solver.build_basis()
        for s in sources:
            solver.ness(s, use_basis=True)
        t_ro = time.perf_counter() - t0
        t0 = time.perf_counter()
        for s in sources[:4]:
            ness_svd(net, s, 1.0)
        t_svd = (time.perf_counter() - t0) / 2 * 40
        print(f"  {n:<4d} {(n+1)**2:<6d} {t_ro:.4f}s        "
              f"{t_svd:.4f}s     {t_svd/t_ro:.0f}x")


def table7():
    print("== 7. Flop model (Table 1 / S3), D=400, n_in=4 ==")
    for sparse in [False, True]:
        print(f"  {'sparse' if sparse else 'dense'}:")
        for m in [1, 16, 100, 10000]:
            c = flop_counts(19, 4, m, sparse=sparse)
            print(f"    sources={m:6d} null/rank1="
                  f"{c['null_space']/c['rank_one']:9.1f}x  "
                  f"trace/rank1={c['trace_row']/c['rank_one']:8.1f}x  "
                  f"obs/rank1={c['rank_one_obs']/c['rank_one']:.2f}x")


def table8():
    print("== 8. Basis saturation: solves vs sources; real vs complex ==")
    rng = np.random.default_rng(16)
    net = random_network(8, rng)
    for n_in in [2, 3, 4]:
        inputs = list(range(n_in))
        solver = RankOneSolver(net, inputs, gamma=0.3)
        solver.build_basis()
        errs = []
        for _ in range(50):
            rho0 = random_source(8, inputs, rng)
            errs.append(excited_rel_error(
                solver.ness(rho0, use_basis=True),
                ness_rankone_ee(net, rho0, 0.3)))
        print(f"  n_in={n_in}: {n_in**2} basis solves serve all "
              f"sources, max recombine err {max(errs):.2e}; real "
              f"inputs need only {n_in*(n_in+1)//2}")
    # coherent vs incoherent source with identical populations
    psi = np.zeros(8, dtype=complex)
    psi[0] = psi[1] = 1 / math.sqrt(2)
    coh = np.outer(psi, psi.conj())
    inc = 0.5 * (site_source(8, 0) + site_source(8, 1))
    for deph in [0.0, 0.1, 1.0, 10.0]:
        net2 = random_network(8, np.random.default_rng(17),
                              dephasing=deph)
        a = ness_rankone_ee(net2, coh, 0.3)
        b = ness_rankone_ee(net2, inc, 0.3)
        print(f"  dephasing={deph:5.1f}: ||rho_coh - rho_inc||_1 = "
              f"{trace_norm(a-b):.4f}")


def table9():
    print("== 9. Observable forms: adjoint vs forward route ==")
    rng = np.random.default_rng(18)
    net = random_network(10, rng)
    inputs = [0, 1, 2, 3]
    for n_obs in [1, 2, 5, 15, 20]:
        obs = []
        for _ in range(n_obs):
            O = np.zeros((10, 10), dtype=complex)
            O[rng.integers(0, 10), rng.integers(0, 10)] = 1.0
            obs.append(0.5 * (O + O.conj().T))
        solver = RankOneSolver(net, inputs, gamma=0.2)
        forms, Y = solver.observable_forms(obs)
        print(f"  N_O={n_obs:3d}: adjoint solves {n_obs+1:3d} vs "
              f"forward basis {len(inputs)**2}; crossover at "
              f"N_O+1 = n_in^2 = 16")
    solver = RankOneSolver(net, inputs, gamma=0.2)
    O = np.diag([0, 0, 0, 0, 1, 0, 0, 0, 0, 0]).astype(complex)
    forms, Y = solver.observable_forms([O])
    print(f"  Y eigenvalues: min {np.linalg.eigvalsh(Y)[0]:.4f} "
          f"max {np.linalg.eigvalsh(Y)[-1]:.4f} (positive definite)")
    sources = [random_source(10, inputs, rng) for _ in range(10000)]
    t0 = time.perf_counter()
    vals = [solver.expectation(forms[0], Y, s) for s in sources]
    print(f"  10000 expectations from forms: "
          f"{time.perf_counter()-t0:.3f}s, mean {np.mean(vals):.4f}")


def table10():
    print("== 10. Exact gradient vs finite differences ==")
    rng = np.random.default_rng(19)
    net = random_network(6, rng)
    rho0 = random_source(6, [0, 1], rng)
    O = np.diag([0, 0, 1, 0, 0, 0]).astype(complex)
    dH = np.zeros((6, 6), dtype=complex)
    dH[0, 2] = dH[2, 0] = 1.0
    g = observable_gradient(net, rho0, 0.5, O, dH)
    print(f"  exact gradient {g:.10f}")
    for eps in [1e-3, 1e-5, 1e-7]:
        vals = []
        for s in (eps, -eps):
            net2 = Network(H=net.H + s * dH, jumps_int=net.jumps_int,
                           exit_vecs=net.exit_vecs)
            vals.append(ness_rankone_ee(net2, rho0, 0.5)[3, 3].real)
        fd = (vals[0] - vals[1]) / (2 * eps)
        print(f"  eps={eps:.0e} central FD {fd:.10f}  err "
              f"{abs(fd-g):.2e}")


def table11():
    print("== 11. QCN 2-4-2 overlap task: Adam (exact grad) vs PSO ==")
    qcn = QCN(2, 4, 2)
    psis, labels, vp, vl = overlap_task(np.random.default_rng(1), 20,
                                       1000)
    theta0 = np.random.default_rng(2).normal(scale=0.5,
                                            size=len(qcn.pairs))
    t0 = time.perf_counter()
    theta, hist = adam_train(qcn, theta0, psis, labels, steps=600)
    t_adam = time.perf_counter() - t0
    print(f"  Adam: cost {hist[0]:.4f} -> {hist[-1]:.4f} in 600 steps "
          f"({t_adam:.2f}s), val acc {qcn.accuracy(theta, vp, vl):.3f}")
    # PSO as in the paper: 25 particles, 150 iterations, box [-5,5]
    rng = np.random.default_rng(3)
    P = 25
    X = rng.uniform(-5, 5, size=(P, len(theta0)))
    X[0] = theta0
    V = np.zeros_like(X)
    costs = np.array([qcn.cost(x, psis, labels) for x in X])
    pbest, pcost = X.copy(), costs.copy()
    gbest = X[np.argmin(costs)].copy()
    t0 = time.perf_counter()
    for _ in range(150):
        r1, r2 = rng.random((2, P, len(theta0)))
        V = 0.9 * V + 0.5 * r1 * (pbest - X) + 0.3 * r2 * (gbest - X)
        X = np.clip(X + V, -5, 5)
        costs = np.array([qcn.cost(x, psis, labels) for x in X])
        better = costs < pcost
        pbest[better], pcost[better] = X[better], costs[better]
        gbest = pbest[np.argmin(pcost)].copy()
    t_pso = time.perf_counter() - t0
    print(f"  PSO : cost -> {pcost.min():.4f} in 150x25 evals "
          f"({t_pso:.2f}s), val acc {qcn.accuracy(gbest, vp, vl):.3f}")
    cross = next((i + 1 for i, c in enumerate(hist)
                  if c <= pcost.min() + 1e-9), None)
    print(f"  Adam reaches PSO final cost at step {cross} "
          f"(paper: 36 steps vs 150x25 PSO evals)")
    # same PSO but every cost via SVD null space (published route)
    def cost_svd(theta):
        net = qcn.network(theta)
        tot = 0.0
        for psi, lab in zip(psis, labels):
            rho0 = np.zeros((qcn.n, qcn.n), dtype=complex)
            rho0[np.ix_(qcn.inputs, qcn.inputs)] = np.outer(psi, psi)
            rho = ness_svd(net, rho0, 1.0)
            J = np.array([rho[r + 1, r + 1].real for r in qcn.exits])
            p = J / J.sum()
            y = np.zeros(2)
            y[lab] = 1.0
            tot += np.sum((p - y) ** 2)
        return tot / len(psis)
    t0 = time.perf_counter()
    for x in X[:5]:
        cost_svd(x)
    per = (time.perf_counter() - t0) / 5
    print(f"  one PSO cost eval via SVD route: {per*1000:.0f} ms "
          f"(3750 evals ~{per*3750:.0f}s) vs rank-one "
          f"{t_pso/3750*1000:.1f} ms")


def table12():
    print("== 12. QCN cost-eval scaling with hidden size M ==")
    rng = np.random.default_rng(20)
    psis, labels, _, _ = overlap_task(np.random.default_rng(1), 20, 10)
    print("  M    D     rank-one eval   svd eval(40 vec)  speedup")
    for M in [2, 4, 8, 12]:
        qcn = QCN(2, M, 2)
        theta = rng.normal(scale=0.5, size=len(qcn.pairs))
        t0 = time.perf_counter()
        for _ in range(5):
            qcn.cost(theta, psis, labels)
        t_ro = (time.perf_counter() - t0) / 5
        net = qcn.network(theta)
        t0 = time.perf_counter()
        for psi in psis[:2]:
            rho0 = np.zeros((qcn.n, qcn.n), dtype=complex)
            rho0[np.ix_(qcn.inputs, qcn.inputs)] = np.outer(psi, psi)
            ness_svd(net, rho0, 1.0)
        t_svd = (time.perf_counter() - t0) / 2 * 40
        print(f"  {M:<4d} {(qcn.n+1)**2:<6d} {t_ro*1000:8.2f} ms    "
              f"{t_svd*1000:9.0f} ms      {t_svd/t_ro:.0f}x")


def table13():
    print("== 13. Dark and near-dark states (Theorem 1 boundary) ==")
    for coup in [0.0, 1e-3, 1e-2, 1e-1, 0.7]:
        net = dark_site_network(4, coupling=coup)
        Aee = a_ee(net)
        rho0 = site_source(4, 3)
        if coup > 0:
            solver = RankOneSolver(net, [3], gamma=0.1)
            dwell = np.trace(solver.solve_g(rho0)).real
            rho = ness_rankone_ee(net, rho0, 0.1)
            p0 = rho[0, 0].real
        else:
            dwell, p0 = float("inf"), 0.0
        print(f"  coupling={coup:<6g} smin(A_ee)="
              f"{smallest_singular(Aee):.2e} dwell={dwell:.6g} "
              f"p0={p0:.4f}")
    # exactly dark: steady state not unique, depends on source
    net = dark_site_network(4, coupling=0.0)
    for src in [0, 3]:
        rho0 = site_source(4, src)
        L = full_liouvillian(net, rho0, 0.1)
        mags = np.sort(np.abs(np.linalg.eigvals(L)))
        print(f"  dark net, source site {src}: two smallest "
              f"|eig(L)| = {mags[0]:.2e}, {mags[1]:.2e} "
              f"(nullity 2: no unique NESS)")


def table14():
    print("== 14. Collective dark state: brightening mechanisms ==")
    psi_dark = np.array([1, -1], dtype=complex) / math.sqrt(2)
    psi_bright = np.array([1, 1], dtype=complex) / math.sqrt(2)
    rho_dark = np.outer(psi_dark, psi_dark.conj())
    rho_bright = np.outer(psi_bright, psi_bright.conj())
    for label, kw in [("splitting", "splitting"),
                      ("dephasing", "dephasing")]:
        for val in [0.01, 0.1, 1.0]:
            net = collective_dark_network(**{kw: val})
            solver = RankOneSolver(net, [0, 1], gamma=1.0)
            d_dark = np.trace(solver.solve_g(rho_dark)).real
            d_bright = np.trace(solver.solve_g(rho_bright)).real
            print(f"  {label}={val:<5g} smin={smallest_singular(a_ee(net)):.2e}"
                  f" dwell dark={d_dark:9.3f} bright={d_bright:.3f}")


def table15():
    print("== 15. Inverse map, reachable targets, assumption "
          "violations ==")
    rng = np.random.default_rng(21)
    net = random_network(6, rng)
    rho0 = random_source(6, [0, 1], rng)
    rho = ness_rankone_ee(net, rho0, 0.3)
    back = inverse_map(net, rho[1:, 1:], rho[0, 0].real, 0.3)
    print(f"  roundtrip source recovery err "
          f"{np.max(np.abs(back-rho0)):.2e}")
    # random target states: how often reachable from inputs {0,1}?
    ok = 0
    for _ in range(200):
        psi = rng.standard_normal(6) + 1j * rng.standard_normal(6)
        psi /= np.linalg.norm(psi)
        target_e = 0.5 * np.outer(psi, psi.conj())
        src = inverse_map(net, target_e, 0.5, 0.3)
        support = np.max(np.abs(src[2:, :])) + np.max(np.abs(src[:, 2:]))
        if support < 1e-9 and np.linalg.eigvalsh(src)[0] >= -1e-9:
            ok += 1
    print(f"  random targets reachable from inputs {{0,1}}: {ok}/200")
    # M3 violation: coherent vacuum-site drive Omega(|0><1|+h.c.)
    # added to H; rank-one formula (which assumes M3) vs true NESS
    for omega in [0.0, 0.01, 0.1, 0.5]:
        d = 7
        H = np.zeros((d, d), dtype=complex)
        H[1:, 1:] = net.H
        H[0, 1] = H[1, 0] = omega
        # build L manually with the drive
        from rankone_lab.core import dissipator_superop, \
            hamiltonian_superop, normalize_state, unvec
        L = hamiltonian_superop(H)
        for V in net.jumps_int:
            Vf = np.zeros((d, d), dtype=complex)
            Vf[1:, 1:] = V
            L = L + dissipator_superop(Vf)
        for w in net.exit_vecs:
            Vf = np.zeros((d, d), dtype=complex)
            Vf[0, 1:] = w.conj()
            L = L + dissipator_superop(Vf)
        evals, evecs = np.linalg.eigh(rho0)
        for p, psi in zip(evals, evecs.T):
            if p <= 1e-14:
                continue
            Vf = np.zeros((d, d), dtype=complex)
            Vf[1:, 0] = math.sqrt(0.3 * p) * psi
            L = L + dissipator_superop(Vf)
        _, _, Vt = np.linalg.svd(L)
        true = normalize_state(unvec(Vt[-1].conj(), d))
        approx = ness_rankone_ee(net, rho0, 0.3)
        print(f"  coherent drive Omega={omega:<5g} rank-one formula "
              f"err {trace_norm(true-approx):.2e}, true vacuum "
              f"coherence {np.max(np.abs(true[0,1:])):.2e}")
    # propagation cost blow-up as gamma shrinks (steps to t=200/gamma)
    for gamma in [0.5, 0.05, 0.005]:
        gap = steady_state_gap(net, rho0, gamma)
        print(f"  gamma={gamma:<6g} relaxation gap={gap:.2e} "
              f"RK steps to 200/gamma at h=0.02: "
              f"{int(200/gamma/0.02):,}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    for fn in [table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10, table11, table12, table13,
               table14, table15]:
        fn()
    print(f"total {time.perf_counter()-t0:.1f}s")
