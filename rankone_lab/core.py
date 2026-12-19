"""Toy simulation of exact rank-one inversion for nonequilibrium steady
states of source-driven open quantum networks.

Paper: Shmuel Lorber, Yonatan Dubi, "Exact Rank-One Inversion for
Nonequilibrium Steady States of Source-Driven Open Quantum Networks",
arXiv:2612.29332 (submitted 17 Dec 2026).

Model (paper Sec. 2): N sites in the single-excitation manifold plus a
vacuum |0>.  Excitations are injected incoherently from the vacuum into
a source state rho0 at rate gamma (M1); internal jumps act within the
sites and exit jumps take an excitation to the vacuum (M2); the
Hamiltonian does not mix vacuum and sites (M3).  Then

    L(rho0) = A + gamma |rho0>><<0|,

with A independent of rho0, and (Theorem 1) A is invertible iff the
steady state is unique with nonzero vacuum population, in which case
rho_st = A^{-1} rho0 / Tr(A^{-1} rho0).  Eliminating the vacuum leaves
the excited block A_ee, which contains neither rho0 nor gamma, and

    rho_e = G rho0 / (Tr(G rho0) + 1/gamma),
    p0    = (1/gamma) / (Tr(G rho0) + 1/gamma),   G = (-A_ee)^{-1}  (6)

Observables are ratios of two small forms on the input sites (Eq. 7),
and exact gradients cost one adjoint solve (Eq. 9).

This module implements the full Liouvillian, A and A_ee, the rank-one
solvers (full and vacuum-eliminated), the standard competitors
(trace-row replacement, dense SVD/eig null space, GMRES on both
systems, RK4 propagation), basis-solution recombination over the input
sites, observable forms, exact gradients, the inverse map, dark /
near-dark constructions, a quantum-classification-network (QCN) toy
with Adam training, and the flop-count model of Table 1 / Sec. S3.

Vectorisation is column stacking: vec(AXB) = (B^T (x) A) vec(X).
Only numpy is required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------------
# basic linear algebra helpers
# ----------------------------------------------------------------------

def vec(X: np.ndarray) -> np.ndarray:
    return np.asarray(X, dtype=complex).reshape(-1, order="F")


def unvec(v: np.ndarray, d: int) -> np.ndarray:
    return np.asarray(v, dtype=complex).reshape((d, d), order="F")


def hermitian_part(X: np.ndarray) -> np.ndarray:
    return 0.5 * (X + X.conj().T)


def trace_norm(X: np.ndarray) -> float:
    return float(np.sum(np.linalg.svd(hermitian_part(X), compute_uv=False)))


def dissipator_superop(V: np.ndarray) -> np.ndarray:
    """Superoperator of D[V] rho = V rho V^dag - 1/2 {V^dag V, rho}."""
    d = V.shape[0]
    I = np.eye(d)
    G = V.conj().T @ V
    return (np.kron(V.conj(), V)
            - 0.5 * np.kron(I, G)
            - 0.5 * np.kron(G.T, I))


def hamiltonian_superop(H: np.ndarray) -> np.ndarray:
    d = H.shape[0]
    I = np.eye(d)
    return -1j * (np.kron(I, H) - np.kron(H.T, I))


def normalize_state(rho: np.ndarray) -> np.ndarray:
    rho = hermitian_part(rho)
    tr = np.trace(rho).real
    if tr < 0:
        rho = -rho
        tr = -tr
    return rho / tr


# ----------------------------------------------------------------------
# network definition
# ----------------------------------------------------------------------

@dataclass
class Network:
    """Excited-block data: Hamiltonian on N sites, internal jumps
    (N x N), and exit vectors w with jump |0><w| (site exit
    sqrt(kappa_j) e_j is the special case w = sqrt(kappa_j) e_j;
    a collective w creates bright/dark combinations)."""

    H: np.ndarray
    jumps_int: list = field(default_factory=list)
    exit_vecs: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.H.shape[0]

    def gamma_op(self) -> np.ndarray:
        """Gamma = sum_{int u exit} V^dag V  (Eq. S1)."""
        G = np.zeros((self.n, self.n), dtype=complex)
        for V in self.jumps_int:
            G += V.conj().T @ V
        for w in self.exit_vecs:
            G += np.outer(w.conj(), w)
        return G

    def exit_op(self) -> np.ndarray:
        """K = sum_exit V^dag V."""
        K = np.zeros((self.n, self.n), dtype=complex)
        for w in self.exit_vecs:
            K += np.outer(w.conj(), w)
        return K


def random_network(n: int, rng: np.random.Generator,
                   dephasing: float = 0.1, decay: float = 0.01,
                   exit_rate: float = 0.05, n_exit: int | None = None,
                   sparse_ring: bool = False) -> Network:
    """Paper Sec. S3 ensembles.  Accuracy ensemble: GUE Hamiltonian
    H = (Z + Z^dag)/(2 sqrt 2), dephasing 0.1 and decay 0.01 on every
    site, floor(N/3) random exit sites with extra rate 0.05.
    Timing ensemble: ring + floor(N/4) long-range bonds, real
    amplitudes/energies ~ N(0,1)."""
    if sparse_ring:
        H = np.diag(rng.standard_normal(n)).astype(complex)
        for i in range(n):
            j = (i + 1) % n
            a = rng.standard_normal()
            H[i, j] += a
            H[j, i] += a
        for _ in range(n // 4):
            i, j = rng.integers(0, n, size=2)
            if i == j:
                continue
            a = rng.standard_normal()
            H[i, j] += a
            H[j, i] += a
    else:
        Z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        H = (Z + Z.conj().T) / (2 * math.sqrt(2))
    jumps = []
    if dephasing > 0:
        for i in range(n):
            V = np.zeros((n, n), dtype=complex)
            V[i, i] = math.sqrt(dephasing)
            jumps.append(V)
    exits = []
    if decay > 0:
        for i in range(n):
            w = np.zeros(n, dtype=complex)
            w[i] = math.sqrt(decay)
            exits.append(w)
    if n_exit is None:
        n_exit = n // 3
    if exit_rate > 0 and n_exit > 0:
        for i in rng.choice(n, size=min(n_exit, n), replace=False):
            w = np.zeros(n, dtype=complex)
            w[i] = math.sqrt(exit_rate)
            exits.append(w)
    return Network(H=H, jumps_int=jumps, exit_vecs=exits)


def random_source(n: int, inputs: list[int],
                  rng: np.random.Generator, real: bool = False) -> np.ndarray:
    """Random pure source supported on the input sites (N x N)."""
    psi = np.zeros(n, dtype=complex)
    if real:
        psi[inputs] = rng.standard_normal(len(inputs))
    else:
        psi[inputs] = (rng.standard_normal(len(inputs))
                       + 1j * rng.standard_normal(len(inputs)))
    psi /= np.linalg.norm(psi)
    return np.outer(psi, psi.conj())


def site_source(n: int, i: int) -> np.ndarray:
    rho = np.zeros((n, n), dtype=complex)
    rho[i, i] = 1.0
    return rho


# ----------------------------------------------------------------------
# superoperators
# ----------------------------------------------------------------------

def a_ee(net: Network) -> np.ndarray:
    """Excited block A_ee (Eq. S1): no source, no vacuum, no gamma."""
    n = net.n
    I = np.eye(n)
    G = net.gamma_op()
    A = hamiltonian_superop(net.H)
    for V in net.jumps_int:
        A = A + np.kron(V.conj(), V)
    A = A - 0.5 * np.kron(I, G) - 0.5 * np.kron(G.T, I)
    return A


def full_liouvillian(net: Network, rho0: np.ndarray,
                     gamma: float) -> np.ndarray:
    """Full L(rho0) on d = N+1 levels (vacuum index 0), built jump by
    jump from Eq. (1) -- independent of the rank-one decomposition."""
    n = net.n
    d = n + 1
    H = np.zeros((d, d), dtype=complex)
    H[1:, 1:] = net.H
    L = hamiltonian_superop(H)
    for V in net.jumps_int:
        Vf = np.zeros((d, d), dtype=complex)
        Vf[1:, 1:] = V
        L = L + dissipator_superop(Vf)
    for w in net.exit_vecs:
        Vf = np.zeros((d, d), dtype=complex)
        Vf[0, 1:] = w.conj()
        L = L + dissipator_superop(Vf)
    # injection: eigendecompose rho0 = sum p_k |psi_k><psi_k|
    evals, evecs = np.linalg.eigh(hermitian_part(rho0))
    for p, psi in zip(evals, evecs.T):
        if p <= 1e-14:
            continue
        Vf = np.zeros((d, d), dtype=complex)
        Vf[1:, 0] = math.sqrt(gamma * p) * psi
        L = L + dissipator_superop(Vf)
    return L


def a_full(net: Network, rho0: np.ndarray, gamma: float) -> np.ndarray:
    """A = L - gamma |rho0>><<0|  (Eq. 3).  Independent of rho0."""
    L = full_liouvillian(net, rho0, gamma)
    d = net.n + 1
    rho0f = np.zeros((d, d), dtype=complex)
    rho0f[1:, 1:] = rho0
    P0 = np.zeros((d, d), dtype=complex)
    P0[0, 0] = 1.0
    return L - gamma * np.outer(vec(rho0f), vec(P0).conj())


def apply_a_ee(net: Network, X: np.ndarray) -> np.ndarray:
    """A_ee applied as an operator map (no Kronecker matrix)."""
    G = net.gamma_op()
    out = -1j * (net.H @ X - X @ net.H)
    for V in net.jumps_int:
        out = out + V @ X @ V.conj().T
    out = out - 0.5 * (G @ X + X @ G)
    return out


# ----------------------------------------------------------------------
# solvers.  Each returns the full (N+1) x (N+1) steady state.
# ----------------------------------------------------------------------

def embed(rho_e: np.ndarray, p0: float) -> np.ndarray:
    n = rho_e.shape[0]
    rho = np.zeros((n + 1, n + 1), dtype=complex)
    rho[0, 0] = p0
    rho[1:, 1:] = rho_e
    return rho


def ness_rankone_ee(net: Network, rho0: np.ndarray, gamma: float,
                    Aee: np.ndarray | None = None) -> np.ndarray:
    """Vacuum-eliminated rank-one solve, Eq. (6)."""
    if Aee is None:
        Aee = a_ee(net)
    g = unvec(np.linalg.solve(-Aee, vec(rho0)), net.n)
    den = np.trace(g).real + 1.0 / gamma
    return embed(hermitian_part(g) / den, (1.0 / gamma) / den)


def ness_rankone_full(net: Network, rho0: np.ndarray,
                      gamma: float) -> np.ndarray:
    """Theorem 1 directly: rho_st = A^{-1} rho0 / Tr(A^{-1} rho0)."""
    A = a_full(net, rho0, gamma)
    d = net.n + 1
    rho0f = np.zeros((d, d), dtype=complex)
    rho0f[1:, 1:] = rho0
    x = unvec(np.linalg.solve(A, vec(rho0f)), d)
    return normalize_state(x)


def ness_trace_row(net: Network, rho0: np.ndarray,
                   gamma: float) -> np.ndarray:
    """Replace the vacuum-population row of L by the trace functional
    (paper Sec. S3) and solve directly, per source."""
    L = full_liouvillian(net, rho0, gamma)
    d = net.n + 1
    M = L.copy()
    M[0, :] = vec(np.eye(d)).conj()
    rhs = np.zeros(d * d, dtype=complex)
    rhs[0] = 1.0
    return normalize_state(unvec(np.linalg.solve(M, rhs), d))


def ness_svd(net: Network, rho0: np.ndarray, gamma: float) -> np.ndarray:
    """Dense SVD null vector of L (the published QCN route)."""
    L = full_liouvillian(net, rho0, gamma)
    _, _, Vt = np.linalg.svd(L)
    return normalize_state(unvec(Vt[-1].conj(), net.n + 1))


def ness_eig(net: Network, rho0: np.ndarray, gamma: float) -> np.ndarray:
    """Eigenvector of L with smallest |eigenvalue|."""
    L = full_liouvillian(net, rho0, gamma)
    evals, evecs = np.linalg.eig(L)
    k = int(np.argmin(np.abs(evals)))
    return normalize_state(unvec(evecs[:, k], net.n + 1))


def gmres(A: np.ndarray, b: np.ndarray, tol: float = 1e-14,
          restart: int = 200, max_restarts: int = 50):
    """Restarted GMRES (paper Sec. S3: rel. tol 1e-14, restart 200,
    no preconditioner).  Returns (x, relative residual, iterations)."""
    n = len(b)
    x = np.zeros(n, dtype=complex)
    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        return x, 0.0, 0
    total = 0
    for _ in range(max_restarts):
        r = b - A @ x
        beta = np.linalg.norm(r)
        if beta / bnorm <= tol:
            break
        m = min(restart, n)
        V = np.zeros((n, m + 1), dtype=complex)
        H = np.zeros((m + 1, m), dtype=complex)
        V[:, 0] = r / beta
        g = np.zeros(m + 1, dtype=complex)
        g[0] = beta
        done = False
        for j in range(m):
            w = A @ V[:, j]
            for i in range(j + 1):
                H[i, j] = np.vdot(V[:, i], w)
                w = w - H[i, j] * V[:, i]
            H[j + 1, j] = np.linalg.norm(w)
            if H[j + 1, j] > 0:
                V[:, j + 1] = w / H[j + 1, j]
            total += 1
            if (j + 1) % 5 != 0 and j != m - 1:
                continue
            y, *_ = np.linalg.lstsq(H[:j + 2, :j + 1], g[:j + 2],
                                    rcond=None)
            res = np.linalg.norm(g[:j + 2] - H[:j + 2, :j + 1] @ y)
            if res / bnorm <= tol or j == m - 1:
                x = x + V[:, :j + 1] @ y
                done = res / bnorm <= tol
                break
        if done:
            break
    relres = np.linalg.norm(b - A @ x) / bnorm
    return x, float(relres), total


def ness_gmres_trace(net: Network, rho0: np.ndarray, gamma: float,
                     **kw) -> np.ndarray:
    L = full_liouvillian(net, rho0, gamma)
    d = net.n + 1
    M = L.copy()
    M[0, :] = vec(np.eye(d)).conj()
    rhs = np.zeros(d * d, dtype=complex)
    rhs[0] = 1.0
    x, _, _ = gmres(M, rhs, **kw)
    return normalize_state(unvec(x, d))


def ness_gmres_ee(net: Network, rho0: np.ndarray, gamma: float,
                  **kw) -> np.ndarray:
    Aee = a_ee(net)
    x, _, _ = gmres(-Aee, vec(rho0), **kw)
    g = unvec(x, net.n)
    den = np.trace(g).real + 1.0 / gamma
    return embed(hermitian_part(g) / den, (1.0 / gamma) / den)


def ness_propagation(net: Network, rho0: np.ndarray, gamma: float,
                     t_end: float, h: float) -> np.ndarray:
    """RK4 propagation of the full Lindblad equation from the vacuum
    (operator form, no Kronecker matrix)."""
    n = net.n
    d = n + 1
    H = np.zeros((d, d), dtype=complex)
    H[1:, 1:] = net.H
    jumps = []
    for V in net.jumps_int:
        Vf = np.zeros((d, d), dtype=complex)
        Vf[1:, 1:] = V
        jumps.append(Vf)
    for w in net.exit_vecs:
        Vf = np.zeros((d, d), dtype=complex)
        Vf[0, 1:] = w.conj()
        jumps.append(Vf)
    evals, evecs = np.linalg.eigh(hermitian_part(rho0))
    for p, psi in zip(evals, evecs.T):
        if p <= 1e-14:
            continue
        Vf = np.zeros((d, d), dtype=complex)
        Vf[1:, 0] = math.sqrt(gamma * p) * psi
        jumps.append(Vf)
    Gs = [V.conj().T @ V for V in jumps]

    def rhs(rho):
        out = -1j * (H @ rho - rho @ H)
        for V, G in zip(jumps, Gs):
            out = out + V @ rho @ V.conj().T - 0.5 * (G @ rho + rho @ G)
        return out

    rho = np.zeros((d, d), dtype=complex)
    rho[0, 0] = 1.0
    steps = int(round(t_end / h))
    for _ in range(steps):
        k1 = rhs(rho)
        k2 = rhs(rho + 0.5 * h * k1)
        k3 = rhs(rho + 0.5 * h * k2)
        k4 = rhs(rho + h * k3)
        rho = rho + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return normalize_state(rho)


def residual(net: Network, rho0: np.ndarray, gamma: float,
             rho_st: np.ndarray) -> float:
    L = full_liouvillian(net, rho0, gamma)
    return float(np.linalg.norm(L @ vec(rho_st)))


def excited_rel_error(rho: np.ndarray, rho_ref: np.ndarray) -> float:
    """Paper Sec. S3 metric: relative trace-norm error of the excited
    block (the absolute full-state error is dominated by p0)."""
    e = rho[1:, 1:]
    r = rho_ref[1:, 1:]
    return trace_norm(e - r) / trace_norm(r)


# ----------------------------------------------------------------------
# many sources: basis solutions, observable forms, gradients
# ----------------------------------------------------------------------

class RankOneSolver:
    """One LU factorisation of -A_ee (via its inverse action on the
    input basis, or adjoint solves for observables), then every source
    is a recombination.  Mirrors Algorithm S1."""

    def __init__(self, net: Network, inputs: list[int], gamma: float):
        self.net = net
        self.inputs = list(inputs)
        self.gamma = gamma
        self.Aee = a_ee(net)
        self._lu = np.linalg.inv(-self.Aee)  # dense stand-in for LU
        self.basis: dict[tuple[int, int], np.ndarray] | None = None
        self.n_solves = 0

    def solve_g(self, rho0: np.ndarray) -> np.ndarray:
        self.n_solves += 1
        return unvec(self._lu @ vec(rho0), self.net.n)

    def build_basis(self) -> None:
        """g_ab = G(|a><b|) for a, b in inputs: n_in^2 solves."""
        self.basis = {}
        for a in self.inputs:
            for b in self.inputs:
                E = np.zeros((self.net.n, self.net.n), dtype=complex)
                E[a, b] = 1.0
                self.basis[(a, b)] = self.solve_g(E)

    def g_from_basis(self, rho0: np.ndarray) -> np.ndarray:
        if self.basis is None:
            self.build_basis()
        g = np.zeros((self.net.n, self.net.n), dtype=complex)
        for (a, b), gab in self.basis.items():
            g = g + rho0[a, b] * gab
        return g

    def ness(self, rho0: np.ndarray, use_basis: bool = False) -> np.ndarray:
        g = self.g_from_basis(rho0) if use_basis else self.solve_g(rho0)
        den = np.trace(g).real + 1.0 / self.gamma
        return embed(hermitian_part(g) / den, (1.0 / self.gamma) / den)

    def observable_forms(self, observables: list[np.ndarray]):
        """X_O and Y of Eq. (7)/(S2) via adjoint solves: one solve per
        observable plus one for Y.  Returns (list of X_O, Y), each
        restricted to the input sites."""
        idx = self.inputs
        forms = []
        for O in observables:
            self.n_solves += 1
            x = unvec(self._lu.conj().T @ vec(O), self.net.n)
            forms.append(hermitian_part(x[np.ix_(idx, idx)]))
        self.n_solves += 1
        y = unvec(self._lu.conj().T @ vec(np.eye(self.net.n)), self.net.n)
        Y = hermitian_part(y[np.ix_(idx, idx)])
        Y = Y + np.eye(len(idx)) / self.gamma
        return forms, Y

    def expectation(self, X_O: np.ndarray, Y: np.ndarray,
                    rho0: np.ndarray) -> float:
        idx = self.inputs
        r = rho0[np.ix_(idx, idx)]
        return float((np.trace(X_O @ r) / np.trace(Y @ r)).real)

    def cycle_time(self, rho0: np.ndarray) -> float:
        """Tr(Y rho0) = Tr(G rho0) + 1/gamma = 1/(gamma p0): mean
        duration of one injection-exit cycle (Sec. S2)."""
        g = self.solve_g(rho0)
        return float(np.trace(g).real + 1.0 / self.gamma)


def observable_gradient(net: Network, rho0: np.ndarray, gamma: float,
                        O: np.ndarray, dH: np.ndarray) -> float:
    """Exact d<O>_st/dtheta for H -> H + theta dH, Eq. (9) in the
    vacuum-eliminated form: one forward solve g = G rho0 and one
    adjoint solve (-A_ee^dag) W = O - <O> I."""
    Aee = a_ee(net)
    g = unvec(np.linalg.solve(-Aee, vec(rho0)), net.n)
    den = np.trace(g).real + 1.0 / gamma
    val = np.trace(O @ g).real / den
    W = unvec(np.linalg.solve(-Aee.conj().T, vec(O - val * np.eye(net.n))),
              net.n)
    dA_g = -1j * (dH @ g - g @ dH)
    return float(np.trace(W.conj().T @ dA_g).real / den)


def inverse_map(net: Network, rho_e: np.ndarray, p0: float,
                gamma: float) -> np.ndarray:
    """Source that produces a target steady state (Sec. S2):
    rho0 = -A_ee(rho_e) / (gamma p0).  Reachable iff the result is
    PSD and supported on the input sites."""
    return hermitian_part(-apply_a_ee(net, rho_e) / (gamma * p0))


# ----------------------------------------------------------------------
# dark / near-dark constructions
# ----------------------------------------------------------------------

def dark_site_network(n: int = 4, coupling: float = 0.0,
                      exit_rate: float = 0.05,
                      dephasing: float = 0.1) -> Network:
    """Site n-1 decoupled (coupling=0) with no exit: a trapped state.
    With coupling>0 it leaks only through the chain: near-dark."""
    H = np.zeros((n, n), dtype=complex)
    for i in range(n - 2):
        H[i, i + 1] = H[i + 1, i] = 0.7
    H[n - 2, n - 1] = H[n - 1, n - 2] = coupling
    jumps = []
    for i in range(n):
        V = np.zeros((n, n), dtype=complex)
        V[i, i] = math.sqrt(dephasing)
        jumps.append(V)
    exits = []
    for i in range(n - 1):
        w = np.zeros(n, dtype=complex)
        w[i] = math.sqrt(exit_rate)
        exits.append(w)
    return Network(H=H, jumps_int=jumps, exit_vecs=exits)


def collective_dark_network(exit_rate: float = 0.2,
                            splitting: float = 0.0,
                            dephasing: float = 0.0) -> Network:
    """Two sites sharing one collective exit w = sqrt(k/2)(e1+e2):
    the antisymmetric state is dark when splitting=0 and no
    dephasing; site-energy splitting or dephasing brightens it."""
    H = np.diag([splitting / 2, -splitting / 2]).astype(complex)
    jumps = []
    if dephasing > 0:
        for i in range(2):
            V = np.zeros((2, 2), dtype=complex)
            V[i, i] = math.sqrt(dephasing)
            jumps.append(V)
    w = math.sqrt(exit_rate / 2) * np.ones(2, dtype=complex)
    return Network(H=H, jumps_int=jumps, exit_vecs=[w])


def smallest_singular(A: np.ndarray) -> float:
    return float(np.linalg.svd(A, compute_uv=False)[-1])


def steady_state_gap(net: Network, rho0: np.ndarray,
                     gamma: float) -> float:
    """Smallest nonzero |eigenvalue| of L: the relaxation rate."""
    L = full_liouvillian(net, rho0, gamma)
    mags = np.sort(np.abs(np.linalg.eigvals(L)))
    return float(mags[1])


# ----------------------------------------------------------------------
# quantum classification network toy (paper Sec. 4 / S5)
# ----------------------------------------------------------------------

class QCN:
    """L-M-Nc network: input nodes couple to every hidden node, hidden
    to each other and to every exit node; real symmetric H; sources
    psi on the input nodes; currents J_r = gamma_out <r|rho_st|r>."""

    def __init__(self, L: int, M: int, Nc: int, gamma: float = 1.0,
                 gamma_out: float = 1.0):
        self.L, self.M, self.Nc = L, M, Nc
        self.n = L + M + Nc
        self.gamma = gamma
        self.gamma_out = gamma_out
        self.inputs = list(range(L))
        self.exits = list(range(L + M, L + M + Nc))
        # free parameters: on-site energies + allowed hoppings
        self.pairs = [(i, i) for i in range(self.n)]
        for i in range(L):
            for j in range(L, L + M):
                self.pairs.append((i, j))
        for i in range(L, L + M):
            for j in range(i + 1, L + M):
                self.pairs.append((i, j))
            for r in self.exits:
                self.pairs.append((i, r))

    def hamiltonian(self, theta: np.ndarray) -> np.ndarray:
        H = np.zeros((self.n, self.n), dtype=complex)
        for t, (i, j) in zip(theta, self.pairs):
            H[i, j] += t
            if i != j:
                H[j, i] += t
        return H

    def network(self, theta: np.ndarray) -> Network:
        exits = []
        for r in self.exits:
            w = np.zeros(self.n, dtype=complex)
            w[r] = math.sqrt(self.gamma_out)
            exits.append(w)
        return Network(H=self.hamiltonian(theta), jumps_int=[],
                        exit_vecs=exits)

    def currents(self, theta: np.ndarray,
                 psis: list[np.ndarray]) -> np.ndarray:
        """Normalised currents p_r = J_r / sum J for each input psi
        (length-L real vectors).  One factorisation + L(L+1)/2 stored
        solutions serve every input (Sec. S5)."""
        net = self.network(theta)
        solver = RankOneSolver(net, self.inputs, self.gamma)
        solver.build_basis()
        out = []
        for psi in psis:
            rho0 = np.zeros((self.n, self.n), dtype=complex)
            rho0[np.ix_(self.inputs, self.inputs)] = np.outer(psi, psi)
            g = solver.g_from_basis(rho0)
            J = np.array([self.gamma_out * g[r, r].real
                          for r in self.exits])
            out.append(J / J.sum())
        return np.array(out)

    def cost(self, theta: np.ndarray, psis: list[np.ndarray],
             labels: list[int]) -> float:
        P = self.currents(theta, psis)
        Y = np.zeros_like(P)
        Y[np.arange(len(labels)), labels] = 1.0
        return float(np.mean(np.sum((P - Y) ** 2, axis=1)))

    def cost_and_grad(self, theta: np.ndarray, psis: list[np.ndarray],
                      labels: list[int]):
        """Exact gradient via Eq. (9): per input one forward g (from
        stored basis) and the Nc adjoint solutions shared by all
        inputs."""
        net = self.network(theta)
        Aee = a_ee(net)
        inv = np.linalg.inv(-Aee)
        # forward basis on inputs
        basis = {}
        for a in self.inputs:
            for b in self.inputs:
                E = np.zeros((self.n, self.n), dtype=complex)
                E[a, b] = 1.0
                basis[(a, b)] = unvec(inv @ vec(E), self.n)
        # adjoint solutions for exit projectors and identity
        adj = []
        for r in self.exits:
            K = np.zeros((self.n, self.n), dtype=complex)
            K[r, r] = self.gamma_out
            adj.append(unvec(inv.conj().T @ vec(K), self.n))
        adj_I = unvec(inv.conj().T @ vec(np.eye(self.n)), self.n)
        grad = np.zeros(len(theta))
        cost = 0.0
        for psi, lab in zip(psis, labels):
            rho0 = np.zeros((self.n, self.n), dtype=complex)
            rho0[np.ix_(self.inputs, self.inputs)] = np.outer(psi, psi)
            g = sum(rho0[a, b] * basis[(a, b)]
                    for a in self.inputs for b in self.inputs)
            den = np.trace(g).real + 1.0 / self.gamma
            J = np.array([self.gamma_out * g[r, r].real
                          for r in self.exits]) / den
            p = J / J.sum()
            y = np.zeros(self.Nc)
            y[lab] = 1.0
            cost += float(np.sum((p - y) ** 2))
            # dp_r/dtheta through J: p = J/sum J, J_r = Tr(K_r g)/den
            # dJ_r = Tr[(W_r - J_r W_I)^dag dA g]/den with W adjoint
            # solutions; then chain rule for p and the squared cost.
            dp_dJ = (np.eye(self.Nc) - np.outer(p, np.ones(self.Nc))) \
                / J.sum()
            dc_dp = 2.0 * (p - y)
            dc_dJ = dp_dJ.T @ dc_dp
            W = sum(dc_dJ[r] * (adj[r] - J[r] * adj_I)
                    for r in range(self.Nc))
            # grad_k = Re Tr[W^dag (-i)(dH g - g dH)]/den for every
            # parameter at once: with A = -i(g W^dag - W^dag g)/den,
            # Tr[A dH] = sum_ij A_ij dH_ji
            A = -1j * (g @ W.conj().T - W.conj().T @ g) / den
            for k, (i, j) in enumerate(self.pairs):
                grad[k] += (A[j, i] + (A[i, j] if i != j else 0.0)).real
        return cost / len(psis), grad / len(psis)

    def accuracy(self, theta: np.ndarray, psis: list[np.ndarray],
                 labels: list[int]) -> float:
        P = self.currents(theta, psis)
        return float(np.mean(np.argmax(P, axis=1) == np.array(labels)))


def overlap_task(rng: np.random.Generator, n_group: int = 20,
                 n_val: int = 1000):
    """Paper Sec. S5 overlap task: two groups of angles, label by
    larger mean overlap eta_g."""
    angles = [rng.uniform(0, 2 * math.pi, n_group) for _ in range(2)]
    psis, labels = [], []
    for g in range(2):
        for x in angles[g]:
            psis.append(np.array([math.cos(x), math.sin(x)]))
            labels.append(g)

    def make(m):
        xs = rng.uniform(0, 2 * math.pi, m)
        P, Y = [], []
        for x in xs:
            psi = np.array([math.cos(x), math.sin(x)])
            eta = [np.mean([abs(math.cos(x - a)) ** 2 for a in angles[g]])
                   for g in range(2)]
            P.append(psi)
            Y.append(int(np.argmax(eta)))
        return P, Y

    val_psis, val_labels = make(n_val)
    return psis, labels, val_psis, val_labels


def adam_train(qcn: QCN, theta0: np.ndarray, psis, labels,
               steps: int = 600, lr: float = 0.05):
    """Adam exactly as Sec. S5 (lr 0.05, beta1 0.9, beta2 0.999,
    eps 1e-8).  Returns (theta, cost history)."""
    theta = theta0.astype(float).copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    hist = []
    for t in range(1, steps + 1):
        c, g = qcn.cost_and_grad(theta, psis, labels)
        hist.append(c)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        mh = m / (1 - 0.9 ** t)
        vh = v / (1 - 0.999 ** t)
        theta = theta - lr * mh / (np.sqrt(vh) + 1e-8)
    return theta, hist


# ----------------------------------------------------------------------
# flop-count model (Table 1 / Sec. S3)
# ----------------------------------------------------------------------

def flop_counts(n_sites: int, n_in: int, n_sources: int,
                n_obs: int = 2, sparse: bool = False) -> dict:
    """Leading operation counts.  Dense: LU 2/3 D^3, solve 2 D^2,
    SVD null vector 20 D^3 with D = (N+1)^2.  Sparse (assumed
    constants of Sec. S3): z = 3.4 D nonzeros, factorisation D^2,
    solve 20 z, Krylov null space 80 matvecs, RK 1201 matvecs."""
    D = (n_sites + 1) ** 2
    if not sparse:
        lu = 2.0 / 3.0 * D ** 3
        solve = 2.0 * D ** 2
        svd = 20.0 * D ** 3
        recombine = 2.0 * n_in ** 2 * D
    else:
        z = 3.4 * D
        lu = float(D) ** 2
        solve = 20.0 * z
        svd = 80.0 * 2.0 * z
        recombine = 2.0 * n_in ** 2 * D
    k = min(n_sources, n_in ** 2)
    rankone = lu + k * solve + max(0, n_sources - k) * min(solve,
                                                           recombine)
    obs = lu + (n_obs + 1) * solve + n_sources * 2.0 * n_in ** 2 \
        * (n_obs + 1)
    return {
        "D": D,
        "null_space": n_sources * svd,
        "trace_row": n_sources * lu,
        "rank_one": rankone,
        "rank_one_obs": obs,
    }
