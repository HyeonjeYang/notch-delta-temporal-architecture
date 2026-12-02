"""Resolved downstream pathways with matched static response and mean response time.

The coarse-grained AS model routes activated Notch back to Delta production
through one first-order ASC stage, S' = d_S [q(A) - S]. A resolved pathway
replaces that single exponential with any stable linear response whose impulse
response k(t) is nonnegative with unit area, i.e. a response-time distribution.
Unit area preserves every equilibrium and every DC gain; the first moment
m_1 = int t k(t) dt is the mean downstream response time. Its transfer function
H(s) = int k(t) exp(-s t) dt satisfies

    H(0) = 1,   |H(i w)| <= 1,   exp(-s m_1) <= H(s) <= 1 for real s >= 0,

the last inequality by Jensen. Mode by mode the loop factors as

    L_mu(s) = L0_mu(s) H(s),   L0_mu(s) = c^T (sI - B_mu)^{-1} b / d_S,

where L0_mu is the loop with an instantaneous downstream layer (the DNA
reduction) and B_mu is the D,N,A plant. Two scalars then classify every mode
for every admissible resolution:

    I    G(mu) = L0_mu(0) > 1            unstable for every H (positive real root);
    II   ||L0_mu||_inf < 1               stable for every H (small-gain theorem);
    III  otherwise                       the outcome depends on H.

The Erlang family H_n(s) = (1 + s m_1/n)^(-n) resolves the downstream layer into
n equal linear stages at fixed m_1. n = 1 with m_1 = 1/d_S is AS exactly, and
n -> infinity is a pure transport delay of length m_1.

The lattice functions realise the same linear loop with three nonlinear
placements of the n stages:

    "S"  q(A) -> Y_1 -> ... -> Y_n = S          (stages after ASC repression)
    "E"  A -> E_1 -> ... -> E_{n-1};  S' = r [q(E_{n-1}) - S]
    "D"  S' = r [q(A) - S];  h_D(S) -> M_1 -> ... -> M_{n-1} drives Delta

with every stage rate r = n/m_1. All three share every equilibrium and every
mode-resolved loop; they differ only in where the nonlinearities sit.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import bmat, diags
from scipy.special import expit

from model.equations import hill_ASC, hill_D
from model.params import NotchDeltaParams

PLACEMENTS = ("S", "E", "D")


# ---------------------------------------------------------------- linear loop

def plant_entries(mu, fp, p: NotchDeltaParams, z: float = 6.0) -> dict:
    """Entries of the mode-resolved D,N,A plant and the two feedback gains.

    Broadcasts over arrays of mu and over arrays of parameters/equilibria, so
    whole parameter samples can be classified without Python loops. Matches
    model.jacobian.jacobian_block entry by entry.
    """
    D, N, A, S = (np.asarray(x, float) for x in fp)
    mu = np.asarray(mu, float)
    get = lambda name: np.asarray(getattr(p, name), float) if not isinstance(p, dict) else np.asarray(p[name], float)
    lam_D, lam_S, Kd = get("lam_D"), get("lam_ASC"), get("Kd")
    n_d, n_S = get("n_d"), get("n_ASC")
    d_D, d_N, d_A, d_S = get("d_D"), get("d_N"), get("d_A"), get("d_ASC")
    f_D, f_N, k = get("f_D"), get("f_N"), get("k_cis")
    logit_D = n_d*(np.log(S) - np.log(Kd))
    logit_S = n_S*(np.log(A) - np.log(Kd))
    sig = lambda x: 1/(1 + np.exp(-x))
    kappa_D = lam_D*n_d*sig(logit_D)*sig(-logit_D)/S
    c_S = -lam_S*n_S*sig(logit_S)*sig(-logit_S)/A
    return dict(a11=-(d_D + (z*f_D + k)*N) + 0*mu, a12=-k*D - f_D*D*mu, a21=-k*N - f_N*N*mu,
                a22=-(d_N + (z*f_N + k)*D) + 0*mu, a31=f_N*N*mu, a32=z*f_N*D + 0*mu,
                d_A=d_A + 0*mu, d_S=d_S + 0*mu, kappa_D=kappa_D + 0*mu, c_S=c_S + 0*mu)


def L0(s, e: dict):
    """Instantaneous-downstream loop L0_mu(s) from plant_entries (closed form)."""
    s = np.asarray(s, complex)
    num = e["a31"]*(s - e["a22"]) + e["a32"]*e["a21"]
    den = (s + e["d_A"])*((s - e["a11"])*(s - e["a22"]) - e["a12"]*e["a21"])
    return e["kappa_D"]*e["c_S"]/e["d_S"]*num/den


def dc_gain(e: dict):
    return L0(0.0, e).real


def peak_gain(e: dict) -> tuple[np.ndarray, np.ndarray]:
    """Exact H-infinity norm ||L0_mu||_inf and its frequency.

    With x = w^2, |L0(i w)|^2 = k^2 (n0 + n1 x) / ((x + e)(x^2 + b x + c)), so
    the stationary points solve one cubic in x. The supremum is the larger of
    the value at x = 0 and at the cubic's nonnegative real roots (|L0| -> 0 as
    x -> infinity).
    """
    a11, a12, a21, a22 = (np.atleast_1d(e[k]) for k in ("a11", "a12", "a21", "a22"))
    a31, a32, dA = np.atleast_1d(e["a31"]), np.atleast_1d(e["a32"]), np.atleast_1d(e["d_A"])
    gain = np.abs(np.atleast_1d(e["kappa_D"]*e["c_S"]/e["d_S"]))
    a11, a12, a21, a22, a31, a32, dA, gain = np.broadcast_arrays(a11, a12, a21, a22, a31, a32, dA, gain)
    n1 = a31**2; n0 = (a32*a21 - a31*a22)**2
    tr = a11 + a22; det = a11*a22 - a12*a21
    ee, bb, cc = dA**2, tr**2 - 2*det, det**2
    # P(x) = n1 Den - (n0 + n1 x) Den',  Den = (x + ee)(x^2 + bb x + cc)
    c3 = -2*n1
    c2 = -(n1*(bb + ee) + 3*n0)
    c1 = -2*n0*(bb + ee)
    c0 = n1*cc*ee - n0*(cc + bb*ee)
    best = _root_gain(n0, n1, ee, bb, cc, np.zeros_like(n0)); xbest = np.zeros_like(n0)
    scale = np.maximum.reduce([np.abs(c3), np.abs(c2), np.abs(c1), np.abs(c0)])
    cubic = np.abs(c3) > 1e-13*scale
    candidates = []
    if cubic.any():
        a, b2, b1, b0 = c3[cubic], c2[cubic], c1[cubic], c0[cubic]
        comp = np.zeros((a.size, 3, 3))
        comp[:, 0, :] = -np.stack([b2/a, b1/a, b0/a], axis=1)
        comp[:, 1, 0] = comp[:, 2, 1] = 1.0
        candidates.append((np.flatnonzero(cubic), np.linalg.eigvals(comp)))
    quad = ~cubic & (np.abs(c2) > 1e-13*scale)
    if quad.any():
        disc = np.sqrt((c1[quad]**2 - 4*c2[quad]*c0[quad]).astype(complex))
        roots = np.stack([(-c1[quad] + disc)/(2*c2[quad]), (-c1[quad] - disc)/(2*c2[quad])], axis=1)
        candidates.append((np.flatnonzero(quad), roots))
    for idx, roots in candidates:
        for j in range(roots.shape[1]):
            r = roots[:, j]
            ok = (np.abs(r.imag) <= 1e-9*np.maximum(1.0, np.abs(r))) & (r.real > 0)
            x = np.where(ok, r.real, 0.0)
            val = np.where(ok, _root_gain(n0[idx], n1[idx], ee[idx], bb[idx], cc[idx], x), -np.inf)
            better = val > best[idx]
            best[idx[better]] = val[better]; xbest[idx[better]] = x[better]
    return gain*best, np.sqrt(xbest)


def _root_gain(n0, n1, ee, bb, cc, x):
    """|L0(i sqrt(x))| without the constant prefactor."""
    return np.sqrt(np.maximum((n0 + n1*x)/((x + ee)*(x*x + bb*x + cc)), 0.0))


def classify(G, hinf) -> np.ndarray:
    """'I' (unstable for every resolution), 'II' (stable for every resolution) or 'III'."""
    G, hinf = np.broadcast_arrays(np.asarray(G, float), np.asarray(hinf, float))
    return np.where(G > 1, "I", np.where(hinf < 1, "II", "III"))


def erlang(s, m1, n):
    """H_n(s) = (1 + s m_1/n)^(-n); n = np.inf gives exp(-s m_1)."""
    s = np.asarray(s, complex)
    return np.exp(-s*m1) if np.isinf(n) else (1 + s*m1/n)**(-n)


def chain_blocks(e: dict, m1, n: int) -> np.ndarray:
    """(3+n)x(3+n) mode blocks of the n-stage Erlang resolution (batched).

    State order D, N, A, Y_1..Y_n, linearised as Y_1' = r [(c_S/d_S) A - Y_1],
    Y_k' = r (Y_{k-1} - Y_k), with kappa_D Y_n entering Delta production.
    n = 1 and m_1 = 1/d_S reproduce jacobian_block exactly.
    """
    shape = np.broadcast(*[np.asarray(v) for v in e.values()], np.asarray(m1)).shape
    J = np.zeros(shape + (3 + n, 3 + n))
    r = n/np.broadcast_to(np.asarray(m1, float), shape)
    J[..., 0, 0] = e["a11"]; J[..., 0, 1] = e["a12"]; J[..., 1, 0] = e["a21"]; J[..., 1, 1] = e["a22"]
    J[..., 2, 0] = e["a31"]; J[..., 2, 1] = e["a32"]; J[..., 2, 2] = -np.asarray(e["d_A"])
    J[..., 0, 2 + n] = e["kappa_D"]
    J[..., 3, 2] = r*np.asarray(e["c_S"])/np.asarray(e["d_S"])
    for k in range(n):
        J[..., 3 + k, 3 + k] = -r
        if k:
            J[..., 3 + k, 2 + k] = r
    return J


def leading(eigs: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Largest real part and |imaginary part| of that root (0 if real)."""
    k = np.argmax(eigs.real, axis=-1)
    lead = np.take_along_axis(eigs, k[..., None], axis=-1)[..., 0]
    return lead.real, np.where(np.abs(lead.imag) > tol, np.abs(lead.imag), 0.0)


def plant_poles(e: dict) -> np.ndarray:
    """Open-loop D,N,A poles of one mode (scalar entries)."""
    B = np.array([[e["a11"], e["a12"], 0.0], [e["a21"], e["a22"], 0.0], [e["a31"], e["a32"], -e["d_A"]]], float)
    return np.linalg.eigvals(B)


def delay_roots(e: dict, m1: float, guesses, iters: int = 80) -> np.ndarray:
    """Pure-delay closed-loop roots, Newton-refined from guesses.

    Uses the quasi-polynomial chi(s) = Den(s) - k N(s) exp(-s m_1), with
    L0 = k N/Den, rather than 1 - L0 exp(-s m_1): a plant pole that nearly
    cancels against a zero of N is then still a root. Scalar mode only.
    Returns distinct converged roots (relative residual < 1e-10), sorted by
    decreasing real part. Plant poles are always added to the guesses.
    """
    k = e["kappa_D"]*e["c_S"]/e["d_S"]

    def chi(s):
        num = e["a31"]*(s - e["a22"]) + e["a32"]*e["a21"]
        den = (s + e["d_A"])*((s - e["a11"])*(s - e["a22"]) - e["a12"]*e["a21"])
        # Scale from term magnitudes, so exact pole-zero cancellations still pass.
        scale = (abs(s) + abs(e["d_A"]))*((abs(s) + abs(e["a11"]))*(abs(s) + abs(e["a22"])) + abs(e["a12"]*e["a21"])) \
            + abs(k)*(abs(e["a31"])*(abs(s) + abs(e["a22"])) + abs(e["a32"]*e["a21"]))*abs(np.exp(-s*m1))
        return den - k*num*np.exp(-s*m1), scale
    roots = []
    seeds = np.r_[np.asarray(guesses, complex).ravel(), plant_poles(e).astype(complex)]
    with np.errstate(all="ignore"):  # divergent guesses are discarded below
        for s in seeds:
            for _ in range(iters):
                h = 1e-7*(1 + abs(s))
                d = (chi(s + h)[0] - chi(s - h)[0])/(2*h)
                step = chi(s)[0]/d
                s = s - step
                if not np.isfinite(s) or abs(step) < 1e-14*(1 + abs(s)):
                    break
            if not np.isfinite(s):
                continue
            val, scale = chi(s)
            if abs(val) < 1e-10*max(scale, 1e-300) and not any(abs(s - q) < 1e-8*(1 + abs(q)) for q in roots):
                roots.append(complex(s))
    return np.array(sorted(roots, key=lambda z: -z.real))


# ------------------------------------------------------------- lattice models

def nstate(n: int) -> int:
    return 3 + n


def initial_state(x3, p: NotchDeltaParams, m, n: int, placement: str = "S"):
    """Stage variables at quasi-steady state of the supplied D,N,A fields."""
    D, N, A = x3
    q = m*p.lam_ASC/p.d_ASC*hill_ASC(A, p)
    if placement == "S":
        extra = [q]*n
    elif placement == "E":
        extra = [A]*(n - 1) + [m*p.lam_ASC/p.d_ASC*hill_ASC(A, p)]
    elif placement == "D":
        extra = [q] + [hill_D(q, p)]*(n - 1)
    else:
        raise ValueError(placement)
    return np.vstack([D, N, A, *[np.array(x, float, copy=True) for x in extra]])


def rhs(t, y, p: NotchDeltaParams, W, m, n: int, m1: float, placement: str = "S"):
    cells = W.shape[0]
    f = y.reshape(3 + n, cells)
    D, N, A, X = f[0], f[1], f[2], f[3:]
    r = n/m1
    sD, sN = W@D, W@N
    out = np.empty_like(f)
    if placement == "S":
        drive = hill_D(X[-1], p)
        out[3] = r*(m*p.lam_ASC/p.d_ASC*hill_ASC(A, p) - X[0])
        out[4:] = r*(X[:-1] - X[1:])
    elif placement == "E":
        drive = hill_D(X[-1], p)
        inputs = np.vstack([A[None], X[:-2]]) if n > 1 else None
        if n > 1:
            out[3:2 + n] = r*(inputs - X[:-1])
            source = X[-2]
        else:
            source = A
        out[2 + n] = r*(m*p.lam_ASC/p.d_ASC*hill_ASC(source, p) - X[-1])
    elif placement == "D":
        S = X[0]
        out[3] = r*(m*p.lam_ASC/p.d_ASC*hill_ASC(A, p) - S)
        if n > 1:
            out[4] = r*(hill_D(S, p) - X[1])
            out[5:] = r*(X[1:-1] - X[2:])
            drive = X[-1]
        else:
            drive = hill_D(S, p)
    else:
        raise ValueError(placement)
    out[0] = p.lam_D*drive - D*(p.d_D + p.f_D*sN + p.k_cis*N)
    out[1] = p.lam_N - N*(p.d_N + p.f_N*sD + p.k_cis*D)
    out[2] = p.f_N*N*sD - p.d_A*A
    return out.ravel()


def _dhill_D(S, p):
    """Vectorised model.equations.dhillD_dS (S > 0)."""
    x = p.n_d*(np.log(S) - np.log(p.Kd))
    return p.n_d*expit(x)*expit(-x)/S


def _dhill_S(A, p):
    """Vectorised model.equations.dhillS_dA (zero at A <= 0)."""
    A = np.asarray(A, float); out = np.zeros_like(A); pos = A > 0
    x = p.n_ASC*(np.log(A[pos]) - np.log(p.Kd))
    out[pos] = -p.n_ASC*expit(x)*expit(-x)/A[pos]
    return out


def jacobian(y, p: NotchDeltaParams, W, m, n: int, m1: float, placement: str = "S"):
    cells = W.shape[0]
    f = y.reshape(3 + n, cells)
    D, N, A, X = f[0], f[1], f[2], f[3:]
    r = n/m1; ns = 3 + n
    sD, sN = W@D, W@N
    B = [[None]*ns for _ in range(ns)]
    B[0][0] = diags(-p.d_D - p.f_D*sN - p.k_cis*N)
    B[0][1] = -diags(p.k_cis*D) - diags(p.f_D*D)@W
    B[1][0] = -diags(p.k_cis*N) - diags(p.f_N*N)@W
    B[1][1] = diags(-p.d_N - p.f_N*sD - p.k_cis*D)
    B[2][0] = diags(p.f_N*N)@W
    B[2][1] = diags(p.f_N*sD)
    B[2][2] = diags(np.full(cells, -p.d_A))
    dq = lambda a: r*m*p.lam_ASC/p.d_ASC*_dhill_S(a, p)
    dh = lambda s: _dhill_D(s, p)
    for k in range(n):
        B[3 + k][3 + k] = diags(np.full(cells, -r))
    if placement == "S":
        B[0][ns - 1] = diags(p.lam_D*dh(X[-1]))
        B[3][2] = diags(dq(A))
        for k in range(1, n):
            B[3 + k][2 + k] = diags(np.full(cells, r))
    elif placement == "E":
        B[0][ns - 1] = diags(p.lam_D*dh(X[-1]))
        if n > 1:
            B[3][2] = diags(np.full(cells, r))
            for k in range(1, n - 1):
                B[3 + k][2 + k] = diags(np.full(cells, r))
            B[ns - 1][ns - 2] = diags(dq(X[-2]))
        else:
            B[3][2] = diags(dq(A))
    elif placement == "D":
        B[3][2] = diags(dq(A))
        if n > 1:
            B[4][3] = diags(r*dh(X[0]))
            for k in range(2, n):
                B[3 + k][2 + k] = diags(np.full(cells, r))
            B[0][ns - 1] = diags(np.full(cells, p.lam_D))
        else:
            B[0][3] = diags(p.lam_D*dh(X[0]))
    return bmat(B, format="csc")
