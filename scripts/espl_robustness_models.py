"""Statically matched nonlinear mediator controls, separate from frozen kernels.

E relaxes to H(A). Repression uses q(H^{-1}(E)), preserving the entire
static A-to-S curve. H is either identity or a saturating Hill induction.
This is a controlled structural stress test, not a fitted E(spl) expression law.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, diags
from scipy.special import expit

from model.equations import hill_D, hill_ASC, dhillD_dS, dhillS_dA
from scripts.espl_models import NVAR


def encode(A, kind="linear", K=1., exponent=1.):
    A = np.asarray(A)
    if kind == "linear": return A
    if kind != "hill" or K <= 0 or exponent <= 0: raise ValueError("invalid induction")
    return expit(exponent * (np.log(A) - np.log(K)))


def decode(E, kind="linear", K=1., exponent=1.):
    E = np.asarray(E)
    if kind == "linear": return E
    return K * np.exp((np.log(E) - np.log1p(-E)) / exponent)


def induction_derivative(A, kind="linear", K=1., exponent=1.):
    if kind == "linear": return np.ones_like(A)
    E = encode(A, kind, K, exponent)
    return exponent * E * (1-E) / A


def unpack(y, p, m, model, kind="linear", K=1., exponent=1.):
    f = np.asarray(y).reshape(NVAR[model], -1)
    D, N, A = f[:3]
    E = f[3] if model in ("AE", "AES") else encode(A, kind, K, exponent)
    U = decode(E, kind, K, exponent) if model in ("AE", "AES") else A
    S = f[-1] if model in ("AS", "AES") else m*p.lam_ASC/p.d_ASC*hill_ASC(U, p)
    return D, N, A, E, S, U


def initial_state(x, p, m, model, kind="linear", K=1., exponent=1., E_factor=1.):
    extra = [encode(E_factor*x[2], kind, K, exponent)] if model in ("AE", "AES") else []
    if model in ("AS", "AES"): extra.append(m*p.lam_ASC/p.d_ASC*hill_ASC(x[2], p))
    return np.vstack([x, *extra])


def rhs(t, y, p, W, m, model, tau, kind="linear", K=1., exponent=1.):
    D, N, A, E, S, U = unpack(y, p, m, model, kind, K, exponent)
    sd, sn = W@D, W@N
    out = [p.lam_D*hill_D(S, p)-D*(p.d_D+p.f_D*sn+p.k_cis*N),
           p.lam_N-N*(p.d_N+p.f_N*sd+p.k_cis*D),
           p.f_N*N*sd-p.d_A*A]
    if model in ("AE", "AES"):
        if tau <= 0: raise ValueError("positive E response time required")
        out.append((encode(A, kind, K, exponent)-E)/tau)
    if model in ("AS", "AES"):
        out.append(p.lam_ASC*m*hill_ASC(U, p)-p.d_ASC*S)
    return np.array(out).ravel()


def jacobian(y, p, W, m, model, tau, kind="linear", K=1., exponent=1.):
    D, N, A, E, S, U = unpack(y, p, m, model, kind, K, exponent)
    cells = len(D); ns = NVAR[model]; sd, sn = W@D, W@N
    b = [[None for _ in range(ns)] for _ in range(ns)]
    b[0][0] = diags(-p.d_D-p.f_D*sn-p.k_cis*N)
    b[0][1] = -diags(p.k_cis*D)-diags(p.f_D*D)@W
    b[1][0] = -diags(p.k_cis*N)-diags(p.f_N*N)@W
    b[1][1] = diags(-p.d_N-p.f_N*sd-p.k_cis*D)
    b[2][0] = diags(p.f_N*N)@W
    b[2][1] = diags(p.f_N*sd)
    b[2][2] = diags(np.full(cells, -p.d_A))
    dprod = p.lam_D*np.array([dhillD_dS(s, p) for s in S])
    qprime = p.lam_ASC*m*np.array([dhillS_dA(u, p) for u in U])
    if model in ("AE", "AES"):
        qprime = qprime/induction_derivative(U, kind, K, exponent)
        b[3][2] = diags(induction_derivative(A, kind, K, exponent)/tau)
        b[3][3] = diags(np.full(cells, -1/tau))
    if model in ("AS", "AES"):
        si = ns-1; ei = 3 if model == "AES" else 2
        b[0][si] = diags(dprod)
        b[si][ei] = diags(qprime)
        b[si][si] = diags(np.full(cells, -p.d_ASC))
    else:
        ei = 3 if model == "AE" else 2
        b[0][ei] = diags(dprod*qprime/p.d_ASC)
    return bmat(b, format="csc")


def integrate(initial, p, W, m, model, tau, kind="linear", K=1., exponent=1.,
              start=0., end=600., tight=False, method="BDF", record=.5):
    times = np.arange(start, end+record/4, record)
    args = (p, W, m, model, tau, kind, K, exponent)
    sol = solve_ivp(lambda t, y: rhs(t, y, *args), (start, end), initial.ravel(),
                    method=method, jac=lambda t, y: jacobian(y, *args), t_eval=times,
                    rtol=1e-11 if tight else 1e-9, atol=1e-14 if tight else 1e-12,
                    max_step=.25 if tight else .5)
    if not sol.success: raise RuntimeError(sol.message)
    fields = sol.y.T.reshape(-1, NVAR[model], W.shape[0]); fields[0] = initial
    if not np.isfinite(fields).all() or fields.min() <= 0:
        raise RuntimeError("nonpositive/nonfinite accepted field; no clipping permitted")
    if kind == "hill" and model in ("AE", "AES") and np.any(fields[:, 3] >= 1):
        raise RuntimeError("accepted saturating E outside its invariant interval")
    return fields, sol.t, dict(nfev=sol.nfev, njev=sol.njev, nlu=sol.nlu)
