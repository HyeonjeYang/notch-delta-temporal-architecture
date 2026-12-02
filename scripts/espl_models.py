"""Statically matched E(spl)-like mediator controls.

E is a normalised effective repressor, not a measured E(spl) protein law.
AS: D,N,A,S; AES: D,N,A,E,S; AE: D,N,A,E with S=Sq(E); DNA: D,N,A.
The original model and its frozen numerical kernels remain unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, diags

from model.equations import hill_D, hill_ASC, dhillD_dS, dhillS_dA
from model.jacobian import jacobian_block

NVAR = {"AS": 4, "AES": 5, "AE": 4, "DNA": 3}


def unpack(y, p, m, model):
    """Return physical D,N,A,E,S, including explicitly identified QSS outputs."""
    fields = np.asarray(y).reshape(NVAR[model], -1)
    D, N, A = fields[:3]
    E = fields[3] if model in ("AES", "AE") else A
    S = fields[-1] if model in ("AS", "AES") else m*p.lam_ASC/p.d_ASC*hill_ASC(E, p)
    return D, N, A, E, S


def initial_state(x3, p, m, model):
    D, N, A = x3
    extra = [A.copy()] if model in ("AES", "AE") else []
    if model in ("AS", "AES"):
        extra.append(m*p.lam_ASC/p.d_ASC*hill_ASC(A, p))
    return np.vstack([D, N, A, *extra])


def rhs(t, y, p, W, m, model, tau_E=0., eta=1.):
    D, N, A, E, S = unpack(y, p, m, model)
    sD, sN = W@D, W@N
    out = [p.lam_D*hill_D(S, p)-D*(p.d_D+p.f_D*sN+p.k_cis*N),
           p.lam_N-N*(p.d_N+p.f_N*sD+p.k_cis*D),
           eta*p.f_N*N*sD-p.d_A*A]
    if model in ("AES", "AE"):
        if tau_E <= 0: raise ValueError("explicit E requires tau_E>0")
        out.append((A-E)/tau_E)
    if model in ("AS", "AES"):
        out.append(p.lam_ASC*m*hill_ASC(E, p)-p.d_ASC*S)
    return np.array(out).ravel()


def jacobian(y, p, W, m, model, tau_E=0., eta=1.):
    D, N, A, E, S = unpack(y, p, m, model)
    cells = len(D); ns = NVAR[model]; sD, sN = W@D, W@N
    blocks = [[None for _ in range(ns)] for _ in range(ns)]
    blocks[0][0] = diags(-p.d_D-p.f_D*sN-p.k_cis*N)
    blocks[0][1] = -diags(p.k_cis*D)-diags(p.f_D*D)@W
    blocks[1][0] = -diags(p.k_cis*N)-diags(p.f_N*N)@W
    blocks[1][1] = diags(-p.d_N-p.f_N*sD-p.k_cis*D)
    blocks[2][0] = eta*diags(p.f_N*N)@W
    blocks[2][1] = eta*diags(p.f_N*sD)
    blocks[2][2] = diags(np.full(cells, -p.d_A))
    dD = p.lam_D*np.array([dhillD_dS(s, p) for s in S])
    dS = p.lam_ASC*m*np.array([dhillS_dA(e, p) for e in E])
    if model in ("AS", "AES"):
        si = ns-1; ei = 3 if model == "AES" else 2
        blocks[0][si] = diags(dD)
        blocks[si][ei] = diags(dS)
        blocks[si][si] = diags(np.full(cells, -p.d_ASC))
    else:
        ei = 3 if model == "AE" else 2
        blocks[0][ei] = diags(dD*dS/p.d_ASC)
    if model in ("AES", "AE"):
        blocks[3][2] = diags(np.full(cells, 1/tau_E))
        blocks[3][3] = diags(np.full(cells, -1/tau_E))
    return bmat(blocks, format="csc")


def mode_block(mu, fp, p, model, tau_E=0.):
    old = jacobian_block(mu, fp, p)
    ns = NVAR[model]; J = np.zeros((ns, ns)); J[:3, :3] = old[:3, :3]
    k, c = old[0, 3], old[3, 2]
    if model == "AS": return old
    if model == "DNA": J[0, 2] += k*c/p.d_ASC
    elif model == "AES":
        J[0, 4] = k; J[4, 3] = c; J[4, 4] = -p.d_ASC
    elif model == "AE": J[0, 3] = k*c/p.d_ASC
    if model in ("AES", "AE"):
        if tau_E <= 0: raise ValueError("explicit E requires tau_E>0")
        J[3, 2] = 1/tau_E; J[3, 3] = -1/tau_E
    return J


def loop(s, mu, fp, p, model, tau_E=0.):
    """Positive-feedback convention: critical point +1; scalar or vector s."""
    J = jacobian_block(mu, fp, p); z = np.asarray(s, dtype=complex)
    M = z[..., None, None]*np.eye(3)-J[:3, :3]
    b = np.broadcast_to(np.array([1., 0., 0.]), (*z.shape, 3))
    plant = np.linalg.solve(M, b[..., None])[..., 2, 0]
    result = J[0, 3]*J[3, 2]*plant/p.d_ASC
    if model in ("AS", "AES"): result = result/(1+z/p.d_ASC)
    if model in ("AES", "AE"): result = result/(1+z*tau_E)
    return result


def blocked_E(t, A0, E0, dA, tau_E):
    """Exact driven linear mediator during eta=0, including equal decay rates."""
    r = 1/tau_E; ea = np.exp(-dA*t); ee = np.exp(-r*t)
    if abs(r-dA) <= 1e-12*max(r, dA):
        driven = r*t*ea
    else:
        driven = r*(ea-ee)/(r-dA)
    return E0*ee+A0*driven


def integrate(initial, p, W, m, model, tau_E=0., eta=1., end=600.,
              method="BDF", tight=False, record=.5, max_step=.5):
    ns = NVAR[model]; cells = W.shape[0]
    initial = np.asarray(initial).reshape(ns, cells)
    times = np.arange(0, end+record/4, record)
    if eta == 0.:
        exclude = [2, 3] if model in ("AES", "AE") else [2]
        keep = np.concatenate([np.arange(i*cells, (i+1)*cells) for i in range(ns) if i not in exclude])
        def reconstruct(t, y):
            f = np.empty((ns, cells)); f.ravel()[keep] = y
            f[2] = initial[2]*np.exp(-p.d_A*t)
            if model in ("AES", "AE"):
                f[3] = blocked_E(t, initial[2], initial[3], p.d_A, tau_E)
            return f.ravel()
        fun = lambda t, y: rhs(t, reconstruct(t, y), p, W, m, model, tau_E, eta)[keep]
        jac = lambda t, y: jacobian(reconstruct(t, y), p, W, m, model, tau_E, eta)[keep, :][:, keep]
        y0 = initial.ravel()[keep]
    else:
        fun = lambda t, y: rhs(t, y, p, W, m, model, tau_E, eta)
        jac = lambda t, y: jacobian(y, p, W, m, model, tau_E, eta)
        y0 = initial.ravel()
    sol = solve_ivp(fun, (0, end), y0, method=method, jac=jac,
                    rtol=1e-11 if tight else 1e-9, atol=1e-14 if tight else 1e-12,
                    max_step=max_step, t_eval=times)
    if not sol.success: raise RuntimeError(sol.message)
    if eta == 0.: fields = np.stack([reconstruct(t, y) for t, y in zip(sol.t, sol.y.T)]).reshape(-1, ns, cells)
    else: fields = sol.y.T.reshape(-1, ns, cells)
    fields[0] = initial
    if not np.all(np.isfinite(fields)) or fields.min() <= 0:
        raise RuntimeError(f"nonpositive/nonfinite accepted trajectory: {fields.min()}")
    return fields, sol.t, dict(nfev=sol.nfev, njev=sol.njev, nlu=sol.nlu)
