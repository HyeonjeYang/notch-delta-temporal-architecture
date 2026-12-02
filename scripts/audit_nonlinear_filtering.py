"""Lightweight analytical audit of nonlinear filtering in the matched AS/AE circuits.

Run from the repository root:

    python scripts/audit_nonlinear_filtering.py            # writes docs/nonlinear_filtering_audit/
    python scripts/audit_nonlinear_filtering.py --plot     # also writes a local diagnostic PNG to output/

CPU only. No 4,000-point design, replicate design or nonlinear cascade survey is rerun.
Every check uses closed-form step responses, small dense matrices, or a few ODE
integrations on a 16-cell graph.

Sections (matching docs/mathematical_audit.md):

A  Analytical reproduction of the Fig. 4B clamped-A comparison at P2.
B  Small-amplitude scaling of the AS-AE difference (absolute and normalised),
   checked against a 50-digit mpmath evaluation to expose floating-point cancellation.
C  Curvature of the actual Hill repression function on the relevant intervals.
D  Exact nonlinear mediator realisation: symbolic substitution, invariance of the
   admissible range, and independent integrations (clamped single cell and a
   16-cell network with heterogeneous competence).
E  Linear-equivalence audit: AS vs AE and the exchanged AES allocation at a
   heterogeneous equilibrium of a 16-cell network.
F  Spot recomputation of headline linear numbers quoted in the manuscript.

Model conventions (main text, Eq. 2): q(A) = chi*lam_S*h_S(A)/d_S,
h_S(A) = 1/(1+(A/Kd)^n_S), tau = 1/d_S.

AS:  tau dS/dt = q(A) - S
AE:  tau dE/dt = A - E,   S = q(E)
For a clamped step A0 -> A1 from the common equilibrium, with u(t) = 1 - exp(-t/tau):
S_AS = (1-u) q(A0) + u q(A1),   S_AE = q((1-u) A0 + u A1).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar, root

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.params import P0, LAM_N_P2, LAM_N_P3, NotchDeltaParams  # noqa: E402
from model.fixed_point import homogeneous_fixed_point  # noqa: E402
from model.equations import hill_ASC  # noqa: E402
from model.jacobian import jacobian_block  # noqa: E402

OUT = ROOT / "docs" / "nonlinear_filtering_audit"
LOCAL = ROOT / "output" / "nonlinear_filtering_audit"
CLAMPED_SOURCE = ROOT / "figures" / "data" / "espl_comparison" / "clamped_A.csv"
CLAMPED_SUMMARY = ROOT / "figures" / "data" / "espl_comparison" / "clamped_summary.csv"
SAMPLE_PARAMETERS = ROOT / "figures" / "data" / "global_sample_parameters.csv"
Z = 6.0


# ----------------------------------------------------------------------------
# Independent Hill function and derivatives (not the repository's log-space code)
# ----------------------------------------------------------------------------
def h_rep(A, K, n):
    x = (np.asarray(A, float) / K) ** n
    return 1.0 / (1.0 + x)


def h_rep_d1(A, K, n):
    A = np.asarray(A, float)
    x = (A / K) ** n
    return -n * x / (A * (1.0 + x) ** 2)


def h_rep_d2(A, K, n):
    A = np.asarray(A, float)
    x = (A / K) ** n
    return n * x * ((n + 1.0) * x - (n - 1.0)) / (A ** 2 * (1.0 + x) ** 3)


def h_act(S, K, n):
    x = (np.asarray(S, float) / K) ** n
    return x / (1.0 + x)


def h_act_d1(S, K, n):
    S = np.asarray(S, float)
    x = (S / K) ** n
    return n * x / (S * (1.0 + x) ** 2)


def inflection(K, n):
    """A at which h_S'' = 0 (exists for n > 1); h_S there equals (n+1)/(2n)."""
    return K * ((n - 1.0) / (n + 1.0)) ** (1.0 / n)


def q_factory(p: NotchDeltaParams, chi: float = 1.0):
    C = chi * p.lam_ASC / p.d_ASC
    q = lambda A: C * h_rep(A, p.Kd, p.n_ASC)
    q1 = lambda A: C * h_rep_d1(A, p.Kd, p.n_ASC)
    q2 = lambda A: C * h_rep_d2(A, p.Kd, p.n_ASC)
    return q, q1, q2, C


def step_pair(q, A0, A1, tau, t):
    u = 1.0 - np.exp(-np.asarray(t, float) / tau)
    s_as = (1.0 - u) * q(A0) + u * q(A1)
    s_ae = q((1.0 - u) * A0 + u * A1)
    return s_as, s_ae, u


def peak_difference(q, A0, A1):
    """Continuous maximiser of |Delta S(u)| on u in [0,1]; returns (u*, |Delta S|max, signed value)."""
    g = lambda u: (1.0 - u) * q(A0) + u * q(A1) - q(A0 + u * (A1 - A0))
    res = minimize_scalar(lambda u: -abs(g(u)), bounds=(0.0, 1.0), method="bounded",
                          options=dict(xatol=1e-12))
    return float(res.x), float(abs(g(res.x))), float(g(res.x))


# ----------------------------------------------------------------------------
# A. Fig. 4B
# ----------------------------------------------------------------------------
def section_A(report, rows_out):
    p = dataclasses.replace(P0, lam_N=LAM_N_P2)
    fp = homogeneous_fixed_point(p)
    A0 = float(fp[2]); tau = 1.0 / p.d_ASC
    q, q1, q2, C = q_factory(p)
    A1 = 2.0 * A0
    # Equilibrium consistency: S* = q(A*); repository hill_ASC vs independent Hill.
    s_star_err = abs(q(A0) - fp[3]) / fp[3]
    grid = np.linspace(1e-3, 5.0, 2001)
    hill_err = float(np.max(np.abs(h_rep(grid, p.Kd, p.n_ASC) - hill_ASC(grid, p))))
    dS = abs(q(A1) - q(A0))
    # Same sampling as scripts/espl_comparison.py: t = 0..80 step 0.1
    t_grid = np.arange(0, 80.01, 0.1)
    s_as, s_ae, u = step_pair(q, A0, A1, tau, t_grid)
    grid_norm_max = float(np.max(np.abs(s_as - s_ae)) / dS)
    t_grid_max = float(t_grid[np.argmax(np.abs(s_as - s_ae))])
    u_star, peak, signed = peak_difference(q, A0, A1)
    t_star = -tau * math.log(1.0 - u_star)
    out = dict(point="P2", lam_N=LAM_N_P2, tau=tau, A0=A0, A1=A1, S_star=float(fp[3]),
               q_A0=float(q(A0)), q_A1=float(q(A1)), common_steady_state_change=float(q(A1) - q(A0)),
               relative_error_S_star_vs_qA0=float(s_star_err),
               max_abs_difference_independent_vs_repository_hill=hill_err,
               normalised_max_difference_on_0p1_grid=grid_norm_max, t_of_grid_max=t_grid_max,
               normalised_max_difference_continuous=peak / dS, absolute_max_difference_continuous=peak,
               signed_difference_at_max_AS_minus_AE=signed, u_at_max=u_star, t_at_max=t_star,
               tau_ln2=tau * math.log(2.0),
               manuscript_value="32.6% of the common steady-state change")
    # Compare with deposited Fig. 4B source data if present locally.
    if CLAMPED_SOURCE.exists():
        stored = {}
        with CLAMPED_SOURCE.open(newline="") as stream:
            for r in csv.DictReader(stream):
                stored.setdefault(float(r["factor"]), []).append(r)
        comp = {}
        for factor, rows in stored.items():
            t = np.array([float(r["time"]) for r in rows])
            a1 = A0 * factor
            sa, se, _ = step_pair(q, A0, a1, tau, t)
            ASs = np.array([float(r["AS_S"]) for r in rows]); AEs = np.array([float(r["AE_S"]) for r in rows])
            AEe = np.array([float(r["AE_E"]) for r in rows])
            e_an = A0 + (1.0 - np.exp(-t / tau)) * (a1 - A0)
            comp[str(factor)] = dict(n_times=len(t), t_min=float(t.min()), t_max=float(t.max()),
                                     max_abs_err_AS_S=float(np.max(np.abs(sa - ASs))),
                                     max_abs_err_AE_S=float(np.max(np.abs(se - AEs))),
                                     max_abs_err_AE_E=float(np.max(np.abs(e_an - AEe))),
                                     stored_normalised_max=float(np.max(np.abs(ASs - AEs)) / abs(q(a1) - q(A0))))
        out["source_data_comparison"] = comp
        out["source_data_file"] = str(CLAMPED_SOURCE.relative_to(ROOT)).replace("\\", "/")
    else:
        out["source_data_comparison"] = "figures/data/espl_comparison/clamped_A.csv not present in this checkout"
    if CLAMPED_SUMMARY.exists():
        with CLAMPED_SUMMARY.open(newline="") as stream:
            out["stored_clamped_summary"] = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    out["figure_note"] = ("In scripts/prepare_paper_figures.py the 'Exact nonlinear E' markers of Fig. 4B are "
                          "evaluated with the AS closed form; they illustrate the analytic identity rather than an "
                          "independent integration. Independent integrations are in Section D here and in "
                          "scripts/espl_realisation_check.py.")
    report["A_fig4B"] = out
    for tt, a, e in zip(t_grid, s_as, s_ae):
        rows_out.append(dict(factor=2.0, time=float(tt), S_AS=float(a), S_AE=float(e),
                             difference_AS_minus_AE=float(a - e),
                             normalised_AS=float((a - q(A0)) / (q(A1) - q(A0))),
                             normalised_AE=float((e - q(A0)) / (q(A1) - q(A0)))))
    return p, A0, tau


# ----------------------------------------------------------------------------
# B. Amplitude scaling with high-precision reference
# ----------------------------------------------------------------------------
def section_B(report, p, A0, tau, scaling_rows):
    import mpmath as mp
    mp.mp.dps = 50
    q, q1, q2, C = q_factory(p)
    K, n = mp.mpf(p.Kd), mp.mpf(p.n_ASC)
    Cm = mp.mpf(p.lam_ASC) / mp.mpf(p.d_ASC)
    qm = lambda A: Cm / (1 + (A / K) ** n)
    A0m = mp.mpf(A0)
    eps_list = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    out = []
    for sign in (+1, -1):
        for eps in eps_list:
            if sign < 0 and eps >= 1.0:
                continue  # A1 = 0 is outside the positive state range
            dA = sign * eps * A0
            A1 = A0 + dA
            u_star, peak, signed = peak_difference(q, A0, A1)
            # 50-digit evaluation at the same u and its own maximiser.
            A1m = A0m + mp.mpf(sign) * mp.mpf(eps) * A0m
            gm = lambda uu: (1 - uu) * qm(A0m) + uu * qm(A1m) - qm(A0m + uu * (A1m - A0m))
            u_hp = mp.findroot(lambda uu: mp.diff(gm, uu), mp.mpf(u_star))
            peak_hp = abs(gm(u_hp))
            lead = 0.125 * q2(A0) * dA ** 2           # (1/2) q'' u(1-u) dA^2 at u=1/2
            dS = abs(q(A1) - q(A0))
            out.append(dict(direction="up" if sign > 0 else "down", dA_over_A0=eps, dA=dA,
                            abs_peak_float64=peak, abs_peak_mp50=float(peak_hp),
                            float64_relative_error=float(abs(peak - peak_hp) / peak_hp),
                            signed_peak_AS_minus_AE=signed,
                            leading_order_prediction=float(lead),
                            ratio_peak_to_leading=float(peak_hp) / lead,
                            u_at_peak=float(u_hp), t_at_peak=float(-tau * mp.log(1 - u_hp)),
                            normalised_peak=float(peak_hp) / dS,
                            normalised_leading_prediction=0.125 * q2(A0) / abs(q1(A0)) * abs(dA),
                            bound_M_over_8_dA2=None))
    # Interpolation-error bound (M = sup |q''| on the interval between A0 and A1).
    for r in out:
        a1 = A0 + r["dA"]
        grid = np.linspace(min(A0, a1), max(A0, a1), 4001)
        M = float(np.max(np.abs(q2(grid))))
        r["M_sup_abs_q2"] = M
        r["bound_M_over_8_dA2"] = M * r["dA"] ** 2 / 8.0
        r["bound_satisfied"] = bool(r["abs_peak_mp50"] <= r["bound_M_over_8_dA2"] * (1 + 1e-12))
        scaling_rows.append(r)
    # Local log-log slopes between consecutive small amplitudes (upward steps).
    up = [r for r in out if r["direction"] == "up"]
    slopes_abs, slopes_norm = [], []
    for a, b in zip(up[:-1], up[1:]):
        slopes_abs.append(dict(between=[a["dA_over_A0"], b["dA_over_A0"]],
                               slope=math.log(b["abs_peak_mp50"] / a["abs_peak_mp50"]) / math.log(b["dA_over_A0"] / a["dA_over_A0"])))
        slopes_norm.append(dict(between=[a["dA_over_A0"], b["dA_over_A0"]],
                                slope=math.log(b["normalised_peak"] / a["normalised_peak"]) / math.log(b["dA_over_A0"] / a["dA_over_A0"])))
    report["B_amplitude_scaling"] = dict(
        q2_at_A0=float(q2(A0)), q1_at_A0=float(q1(A0)),
        leading_coefficient_abs=float(0.125 * q2(A0)),
        leading_coefficient_normalised=float(0.125 * q2(A0) / abs(q1(A0))),
        local_slopes_absolute_up=slopes_abs, local_slopes_normalised_up=slopes_norm,
        max_float64_relative_error=max(r["float64_relative_error"] for r in out),
        all_bounds_satisfied=all(r["bound_satisfied"] for r in out),
        all_signed_peaks_nonnegative=all(r["signed_peak_AS_minus_AE"] >= 0 for r in out),
        rows=len(out))


# ----------------------------------------------------------------------------
# C. Curvature over the relevant intervals
# ----------------------------------------------------------------------------
def section_C(report, p, A0):
    q, q1, q2, C = q_factory(p)
    K, n = p.Kd, p.n_ASC
    Ai = inflection(K, n)
    grid = np.linspace(A0, 2 * A0, 2001)
    fd_h = 1e-4
    fd = (q(grid + fd_h) - 2 * q(grid) + q(grid - fd_h)) / fd_h ** 2
    p3 = dataclasses.replace(P0, lam_N=LAM_N_P3)
    A0_p3 = float(homogeneous_fixed_point(p3)[2])
    p0_A = float(homogeneous_fixed_point(P0)[2])
    # Threshold positions: candidate h_S >= 0.8 and suppressed h_S <= 0.2 relative to h_S at inflection.
    n_range = [0.8 * n, 1.25 * n]
    report["C_curvature"] = dict(
        Kd=K, n_S=n, inflection_A=Ai, h_S_at_inflection=(n + 1) / (2 * n),
        P2_A0=A0, P2_interval=[A0, 2 * A0], P2_interval_above_inflection=bool(A0 > Ai),
        min_q2_on_P2_step_interval=float(np.min(q2(grid))), max_q2_on_P2_step_interval=float(np.max(q2(grid))),
        max_rel_err_analytic_vs_finite_difference_q2=float(np.max(np.abs(fd - q2(grid)) / np.abs(q2(grid)))),
        P2_half_step_interval=[A0 / 2, A0], P2_half_step_above_inflection=bool(A0 / 2 > Ai),
        P3_A0=A0_p3, P0_A0=p0_A,
        A_at_candidate_threshold_hS_0p8=K * (0.25) ** (1 / n),
        A_at_suppressed_threshold_hS_0p2=K * (4.0) ** (1 / n),
        conclusion=("q is concave for A below the inflection (h_S > (n+1)/(2n)) and convex above it; it is not "
                    "globally convex or concave. The P2 doubling step lies entirely in the convex region, so "
                    "S_AS >= S_AE throughout (AS lags AE in normalised terms after an increase in A)."),
        neighbourhood_n_S_range=n_range,
        h_S_inflection_range_over_neighbourhood=[(n_range[1] + 1) / (2 * n_range[1]), (n_range[0] + 1) / (2 * n_range[0])],
        readout_thresholds_straddle_inflection=bool(0.8 > (n_range[0] + 1) / (2 * n_range[0]) and 0.2 < (n_range[1] + 1) / (2 * n_range[1])))


# ----------------------------------------------------------------------------
# Small periodic triangular graph and independent network right-hand sides
# ----------------------------------------------------------------------------
def tri_adjacency(rows, cols):
    offs = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (-1, 1)]
    N = rows * cols
    W = np.zeros((N, N))
    for r in range(rows):
        for c in range(cols):
            for dr, dc in offs:
                W[r * cols + c, ((r + dr) % rows) * cols + (c + dc) % cols] = 1.0
    return W


def rhs_network(model, p, W, chi, tauE=None, tauS=None):
    """model in {'AS','AE','MED','AES'}; MED = saturating mediator realisation (Eq. 9).
    State vector: D,N,A then the downstream state(s) per cell."""
    N = W.shape[0]
    K, nD, nS = p.Kd, p.n_d, p.n_ASC
    C = chi * p.lam_ASC / p.d_ASC
    tauS = 1.0 / p.d_ASC if tauS is None else tauS

    def S_of(y):
        if model == "AS":
            return y[3 * N:4 * N]
        if model == "AE":
            return C * h_rep(y[3 * N:4 * N], K, nS)
        if model == "MED":
            return C * (1.0 - y[3 * N:4 * N])
        if model == "AES":
            return y[4 * N:5 * N]
        raise ValueError(model)

    def f(t, y):
        D, Nn, A = y[:N], y[N:2 * N], y[2 * N:3 * N]
        S = S_of(y)
        uN, uD = W @ Nn, W @ D
        dD = p.lam_D * h_act(S, K, nD) - p.d_D * D - p.f_D * D * uN - p.k_cis * Nn * D
        dN = p.lam_N - p.d_N * Nn - p.f_N * Nn * uD - p.k_cis * Nn * D
        dA = p.f_N * Nn * uD - p.d_A * A
        if model == "AS":
            dX = [(C * h_rep(A, K, nS) - y[3 * N:4 * N]) / tauS]
        elif model == "AE":
            dX = [(A - y[3 * N:4 * N]) / tauE]
        elif model == "MED":
            dX = [(1.0 - h_rep(A, K, nS) - y[3 * N:4 * N]) / tauS]
        else:  # AES: E then S
            E = y[3 * N:4 * N]
            dX = [(A - E) / tauE, (C * h_rep(E, K, nS) - y[4 * N:5 * N]) / tauS]
        return np.concatenate([dD, dN, dA, *dX])

    return f, S_of


def num_jacobian(f, y, h=1e-7):
    n = len(y)
    J = np.zeros((n, n))
    f0 = f(0.0, y)
    for k in range(n):
        dy = np.zeros(n); step = h * max(1.0, abs(y[k])); dy[k] = step
        J[:, k] = (f(0.0, y + dy) - f(0.0, y - dy)) / (2 * step)
    return J


# ----------------------------------------------------------------------------
# D. Exact mediator realisation
# ----------------------------------------------------------------------------
def section_D(report):
    import sympy as sp
    t = sp.symbols("t")
    C, tau = sp.symbols("C tau", positive=True)
    hS = sp.Function("h")(t)            # h_S(A_i(t)), arbitrary input signal
    E = sp.Function("E")(t)
    S = C * (1 - E)
    Edot = (1 - hS - E) / tau            # mediator law
    Sdot = sp.diff(S, t).subs(sp.Derivative(E, t), Edot)
    residual = sp.simplify(Sdot - (C * hS - S) / tau)   # should vanish: AS law
    # Time-varying competence breaks the identity (extra +C'(t)(1-E) term in dS/dt).
    Ct = sp.Function("C")(t)
    St = Ct * (1 - E)
    resid_t = sp.simplify(sp.diff(St, t).subs(sp.Derivative(E, t), Edot) - (Ct * hS - St) / tau)

    # Clamped single-cell, time-varying input: AS vs mediator, Radau tight tolerances.
    p = dataclasses.replace(P0, lam_N=LAM_N_P2)
    A0 = float(homogeneous_fixed_point(p)[2]); tauS = 1.0 / p.d_ASC
    Cc = p.lam_ASC / p.d_ASC
    Ain = lambda tt: A0 * (1.0 + 0.9 * math.sin(0.21 * tt) + (0.8 if tt > 30 else 0.0))
    f_as = lambda tt, y: [(Cc * h_rep(Ain(tt), p.Kd, p.n_ASC) - y[0]) / tauS]
    f_me = lambda tt, y: [(1.0 - h_rep(Ain(tt), p.Kd, p.n_ASC) - y[0]) / tauS]
    S0 = Cc * float(h_rep(A0, p.Kd, p.n_ASC))
    T = np.linspace(0, 120, 2401)
    kw = dict(method="Radau", rtol=1e-11, atol=1e-13, t_eval=T, max_step=0.25)
    a = solve_ivp(f_as, (0, 120), [S0], **kw)
    b = solve_ivp(f_me, (0, 120), [1.0 - S0 / Cc], **kw)
    single_err = float(np.max(np.abs(a.y[0] - Cc * (1.0 - b.y[0]))) / Cc)

    # 16-cell periodic triangular network, heterogeneous competence, P3 (lam_N = 5.623).
    p3 = dataclasses.replace(P0, lam_N=LAM_N_P3)
    W = tri_adjacency(4, 4)
    rng = np.random.default_rng(20261202)
    chi = np.full(16, 0.02); chi[[5, 6, 9, 10]] = 1.0; chi[5] = 1.5
    fp = homogeneous_fixed_point(p3)
    x0 = np.concatenate([fp[0] * (1 + 0.05 * rng.standard_normal(16)),
                         fp[1] * (1 + 0.05 * rng.standard_normal(16)),
                         fp[2] * (1 + 0.05 * rng.standard_normal(16))])
    Cn = chi * p3.lam_ASC / p3.d_ASC
    S_init = Cn * rng.uniform(0.05, 0.95, 16)          # admissible: 0 < S < C
    f_AS, _ = rhs_network("AS", p3, W, chi)
    f_ME, S_ME = rhs_network("MED", p3, W, chi)
    T = np.linspace(0, 300, 1201)
    kw = dict(method="Radau", rtol=1e-11, atol=1e-13, t_eval=T, max_step=0.5)
    ra = solve_ivp(f_AS, (0, 300), np.concatenate([x0, S_init]), **kw)
    rm = solve_ivp(f_ME, (0, 300), np.concatenate([x0, 1.0 - S_init / Cn]), **kw)
    Ya, Ym = ra.y, rm.y
    Sm = Cn[:, None] * (1.0 - Ym[48:64])
    scale = lambda x: np.maximum(1.0, np.abs(x))
    err_DNA = float(np.max(np.abs(Ya[:48] - Ym[:48]) / scale(Ya[:48])))
    err_S = float(np.max(np.abs(Ya[48:64] - Sm) / scale(Ya[48:64])))
    E_range = [float(Ym[48:64].min()), float(Ym[48:64].max())]
    report["D_exact_realisation"] = dict(
        symbolic_residual_constant_competence=str(residual),
        symbolic_residual_time_varying_competence=str(resid_t),
        single_cell_time_varying_clamped_input=dict(solver="Radau rtol1e-11 atol1e-13", horizon=120,
                                                    max_abs_S_error_over_C=single_err),
        network_16_cells=dict(point="P3", graph="4x4 periodic triangular, degree 6", competence=chi.tolist(),
                              solver="Radau rtol1e-11 atol1e-13 max_step0.5", horizon=300,
                              initial="matched physical D,N,A; S_i(0)=C_i*U(0.05,0.95); E_i(0)=1-S_i(0)/C_i",
                              max_scaled_error_DNA=err_DNA, max_scaled_error_S=err_S, E_range=E_range,
                              E_within_unit_interval=bool(E_range[0] >= -1e-12 and E_range[1] <= 1 + 1e-12),
                              success=bool(ra.success and rm.success)),
        invariance=("E in [0,1] is forward invariant because 1-h_S(A) is in [0,1] (dE/dt >= 0 at E=0, <= 0 at E=1); "
                    "equivalently S in [0,C_i] for AS. Initial S_i outside [0,C_i] map to E_i outside [0,1]: "
                    "still an exact trajectory of the ODE but not a nonnegative mediator level."),
        assumptions=["chi_i constant in time (otherwise dS/dt gains +C'(t)(1-E))",
                     "tau_E equals tau_S = 1/d_S (compensated turnover changes both together)",
                     "initial conditions mapped by E_i(0) = 1 - S_i(0)/C_i"])


# ----------------------------------------------------------------------------
# E. Linear equivalence at a heterogeneous equilibrium
# ----------------------------------------------------------------------------
def section_E(report):
    p3 = dataclasses.replace(P0, lam_N=LAM_N_P3)
    W = tri_adjacency(4, 4)
    chi = np.full(16, 0.02); chi[[5, 6, 9, 10]] = 1.0; chi[5] = 1.5
    Cn = chi * p3.lam_ASC / p3.d_ASC
    fp = homogeneous_fixed_point(p3)
    rng = np.random.default_rng(7)
    f_AS, _ = rhs_network("AS", p3, W, chi)
    x0 = np.concatenate([fp[0] * (1 + 0.05 * rng.standard_normal(16)), fp[1] * np.ones(16),
                         fp[2] * np.ones(16), Cn * 0.5])
    r = solve_ivp(f_AS, (0, 2000), x0, method="Radau", rtol=1e-10, atol=1e-12)
    sol = root(lambda y: f_AS(0, y), r.y[:, -1], tol=1e-14)
    y = sol.x
    resid = float(np.max(np.abs(f_AS(0, y))))
    D, Nn, A, S = y[:16], y[16:32], y[32:48], y[48:64]
    tau0 = 1.0 / p3.d_ASC
    # Analytic Jacobians (independent of numerical differentiation)
    def J_plant():
        Jd = np.zeros((48, 48))
        uN, uD = W @ Nn, W @ D
        Jd[:16, :16] = np.diag(-p3.d_D - p3.f_D * uN - p3.k_cis * Nn)
        Jd[:16, 16:32] = np.diag(-p3.k_cis * D) - p3.f_D * D[:, None] * W
        Jd[16:32, :16] = np.diag(-p3.k_cis * Nn) - p3.f_N * Nn[:, None] * W
        Jd[16:32, 16:32] = np.diag(-p3.d_N - p3.f_N * uD - p3.k_cis * D)
        Jd[32:48, :16] = p3.f_N * Nn[:, None] * W
        Jd[32:48, 16:32] = np.diag(p3.f_N * uD)
        Jd[32:48, 32:48] = np.diag(-p3.d_A * np.ones(16))
        return Jd
    B = J_plant()
    bD = p3.lam_D * h_act_d1(S, p3.Kd, p3.n_d)       # dDdot/dS per cell
    qprime = Cn * h_rep_d1(A, p3.Kd, p3.n_ASC)       # dq_i/dA at A_i*
    I16 = np.eye(16)

    def chain(taus, entry_gain):
        """Plant plus a serial chain of first-order stages; S is the last stage.
        entry_gain multiplies dA into the first stage; nonlinearity position set by entry/exit gains."""
        m = len(taus)
        J = np.zeros((48 + 16 * m, 48 + 16 * m))
        J[:48, :48] = B
        for k, tk in enumerate(taus):
            sl = slice(48 + 16 * k, 64 + 16 * k)
            J[sl, sl] = -I16 / tk
            if k == 0:
                J[sl, 32:48] = np.diag(entry_gain[0]) / tk
            else:
                prev = slice(48 + 16 * (k - 1), 64 + 16 * (k - 1))
                J[sl, prev] = np.diag(entry_gain[k]) / tk
        return J

    one = np.ones(16)
    # AS: S stage receives q'(A) dA.  D row reads S.
    J_AS = chain([tau0], [qprime]); J_AS[:16, 48:64] = np.diag(bD)
    # AE: E stage receives dA; D row reads S = q'(A*) E.
    J_AE = chain([tau0], [one]); J_AE[:16, 48:64] = np.diag(bD * qprime)
    # AES (tau_S, tau_E) = (tau0, 4 tau0) and (4 tau0, tau0): E first (receives dA), S second (receives q' dE).
    J_a = chain([4 * tau0, tau0], [one, qprime]); J_a[:16, 64:80] = np.diag(bD)
    J_b = chain([tau0, 4 * tau0], [one, qprime]); J_b[:16, 64:80] = np.diag(bD)
    # Cross-check AS Jacobian against numerical differentiation of the network RHS.
    Jn = num_jacobian(f_AS, y)
    jac_err = float(np.max(np.abs(Jn - J_AS)) / np.max(np.abs(J_AS)))
    ev = lambda J: np.sort_complex(np.linalg.eigvals(J))
    eAS, eAE, ea, eb = ev(J_AS), ev(J_AE), ev(J_a), ev(J_b)
    match = lambda x, y_: float(np.max(np.abs(x - y_)) / np.max(np.abs(x)))
    # Similarity T = blockdiag(I, diag(q')) maps AE coordinates to AS coordinates.
    T = np.eye(64); T[48:64, 48:64] = np.diag(qprime)
    sim_err = float(np.max(np.abs(T @ J_AE @ np.linalg.inv(T) - J_AS)) / np.max(np.abs(J_AS)))
    report["E_linear_equivalence"] = dict(
        point="P3", graph="4x4 periodic triangular", equilibrium_residual_max=resid,
        A_range=[float(A.min()), float(A.max())], S_over_C_range=[float((S / Cn).min()), float((S / Cn).max())],
        min_abs_qprime=float(np.min(np.abs(qprime))), max_abs_qprime=float(np.max(np.abs(qprime))),
        condition_number_T=float(np.linalg.cond(T)),
        analytic_vs_numerical_AS_jacobian_rel_err=jac_err,
        similarity_T_JAE_Tinv_minus_JAS_rel=sim_err,
        eig_AS_vs_AE_rel=match(eAS, eAE), eig_AES_swap_rel=match(ea, eb),
        leading_real_part_AS=float(eAS.real.max()), leading_real_part_AES=float(ea.real.max()),
        heterogeneous=bool(np.ptp(A) > 1e-3),
        note=("AS and AE share every equilibrium (E_i*=A_i*, S_i*=q_i(A_i*)). Their linearisations are similar via "
              "T=blockdiag(I, diag(q_i'(A_i*))), valid whenever every q_i'(A_i*) != 0 (true for A_i*>0, chi_i>0). "
              "AES with exchanged (tau_S,tau_E) has the same per-cell transfer function q_i'/((1+s tau_E)(1+s tau_S)); "
              "both two-state realisations are minimal, so the closed loops are similar. Equal spectra do not imply "
              "equal nonlinear trajectories (Section A)."))


# ----------------------------------------------------------------------------
# F. Headline linear numbers
# ----------------------------------------------------------------------------
def tri_mu(L=24):
    k = 2 * np.pi * np.arange(L) / L
    k1, k2 = np.meshgrid(k, k)
    mu = 2 * np.cos(k1) + 2 * np.cos(k2) + 2 * np.cos(k1 - k2)
    return np.unique(np.round(mu.ravel(), 10))


def plant_and_loop(p, mu, fp=None):
    fp = homogeneous_fixed_point(p) if fp is None else fp
    J = jacobian_block(mu, fp, p)
    # Independent check of the Jacobian entries from the equations.
    D, N, A, S = fp
    J2 = np.array([[-p.d_D - Z * p.f_D * N - p.k_cis * N, -D * (p.k_cis + mu * p.f_D), 0, p.lam_D * h_act_d1(S, p.Kd, p.n_d)],
                   [-N * (p.k_cis + mu * p.f_N), -p.d_N - Z * p.f_N * D - p.k_cis * D, 0, 0],
                   [mu * p.f_N * N, Z * p.f_N * D, -p.d_A, 0],
                   [0, 0, p.lam_ASC * h_rep_d1(A, p.Kd, p.n_ASC), -p.d_ASC]], float)
    return J, J2


def gain(J, d_S):
    B, b, c = J[:3, :3], J[:3, 3], J[3, :3]
    return float(c @ np.linalg.solve(-B, b) / d_S)


def erlang_block(J, r, tau_bar):
    """(3+r)-state block: plant, then r equal stages of rate r/tau_bar; S = last stage."""
    B, b, c = J[:3, :3], J[:3, 3], J[3, :3]
    d_S = -J[3, 3]
    qprime_c = c / d_S                       # q'(A*) e_A^T
    n = 3 + r; M = np.zeros((n, n)); M[:3, :3] = B; k = r / tau_bar
    M[:3, n - 1] = b
    M[3, :3] = k * qprime_c; M[3, 3] = -k
    for j in range(4, n):
        M[j, j - 1] = k; M[j, j] = -k
    return M


def lead(M):
    e = np.linalg.eigvals(M)
    i = np.argmax(e.real)
    return float(e[i].real), float(abs(e[i].imag))


def section_F(report):
    out = {}
    jac_err = 0.0
    for name, lam in [("P0", 1.0), ("P2", LAM_N_P2), ("P3", LAM_N_P3)]:
        p = dataclasses.replace(P0, lam_N=lam)
        for mu in (-3.0, 6.0):
            J, J2 = plant_and_loop(p, mu)
            jac_err = max(jac_err, float(np.max(np.abs(J - J2))))
    out["max_abs_jacobian_entry_difference_repository_vs_independent"] = jac_err
    out["G_minus3_P0"] = gain(jacobian_block(-3.0, homogeneous_fixed_point(P0), P0), P0.d_ASC)
    crit = brentq(lambda lam: gain(jacobian_block(-3.0, homogeneous_fixed_point(dataclasses.replace(P0, lam_N=lam)),
                                                   dataclasses.replace(P0, lam_N=lam)), P0.d_ASC) - 1.0, 1.0, 2.0, xtol=1e-13)
    out["lam_N_critical_from_G"] = crit
    pole = brentq(lambda lam: lead(jacobian_block(-3.0, homogeneous_fixed_point(dataclasses.replace(P0, lam_N=lam)),
                                                  dataclasses.replace(P0, lam_N=lam)))[0], 1.0, 2.0, xtol=1e-13)
    out["lam_N_critical_from_pole"] = pole
    p2 = dataclasses.replace(P0, lam_N=LAM_N_P2); fp2 = homogeneous_fixed_point(p2)
    JK = jacobian_block(-3.0, fp2, p2); JU = jacobian_block(6.0, fp2, p2)
    out["P2_K_rate_AS"] = lead(JK)[0]
    B, b, c = JK[:3, :3], JK[:3, 3], JK[3, :3]
    out["P2_K_rate_QSS"] = lead(B + np.outer(b, c) / p2.d_ASC)[0]
    out["P2_G_6"] = gain(JU, p2.d_ASC)
    er = {}
    for r in (1, 2, 3, 4, 8):
        k_rate = lead(erlang_block(JK, r, 10.0)); u_rate = lead(erlang_block(JU, r, 10.0))
        er[str(r)] = dict(K_leading_real=k_rate[0], K_imag=k_rate[1], uniform_leading_real=u_rate[0], uniform_omega=u_rate[1])
    out["P2_erlang_tau10"] = er
    mus = tri_mu(24)
    out["n_distinct_graph_eigenvalues"] = int(len(mus)); out["mu_min"] = float(mus.min())
    unstable = [m for m in mus if abs(m - 6.0) > 1e-9 and lead(jacobian_block(m, fp2, p2))[0] > 1e-12]
    out["P2_unstable_distinct_nonuniform_modes"] = len(unstable)
    gains = [gain(jacobian_block(m, fp2, p2), p2.d_ASC) for m in mus]
    out["P2_argmax_static_gain_mu"] = float(mus[int(np.argmax(gains))])
    # Near-onset first-moment law at lam_N slightly above critical.
    lam = crit * (1 + 2e-3); p = dataclasses.replace(P0, lam_N=lam); fp = homogeneous_fixed_point(p)
    J = jacobian_block(-3.0, fp, p); B, b, c = J[:3, :3], J[:3, 3], J[3, :3]
    G = gain(J, p.d_ASC)
    Binv_b = np.linalg.solve(B, b)
    tau_p = float(c @ np.linalg.solve(B, Binv_b) / (p.d_ASC * G))
    fm = {}
    for r in (1, 8, 32):
        exact = lead(erlang_block(J, r, 1.0 / p.d_ASC))[0]
        pred = (G - 1) / (G * (tau_p + 1.0 / p.d_ASC))
        fm[str(r)] = dict(exact_rate=exact, first_moment=pred, relative_error=abs(pred / exact - 1))
    out["first_moment_near_onset"] = dict(lam_N=lam, G=G, tau_p=tau_p, tau_bar=1.0 / p.d_ASC, by_depth=fm)
    # Sample 1730 and the cis/trans parameter count (no equilibria recomputed for the count).
    if SAMPLE_PARAMETERS.exists():
        names = [f.name for f in dataclasses.fields(NotchDeltaParams)]
        count = 0; total = 0; s1730 = None
        with SAMPLE_PARAMETERS.open(newline="") as stream:
            for r in csv.DictReader(stream):
                total += 1
                pp = NotchDeltaParams(**{n_: float(r[n_]) for n_ in names})
                count += pp.k_cis >= 3.0 * max(pp.f_D, pp.f_N)
                if int(r["sample_id"]) == 1730:
                    s1730 = pp
        out["cis_trans_condition_count"] = dict(satisfied=int(count), total=total)
        fp = homogeneous_fixed_point(s1730); J = jacobian_block(-3.0, fp, s1730)
        e = np.linalg.eigvals(J); e = e[np.argsort(-e.real)]
        out["sample_1730"] = dict(G_minus3=gain(J, s1730.d_ASC), leading_poles=[[float(z.real), float(z.imag)] for z in e[:2]])
        # AES with tau_E = 10: tau_E dE/dt = A - E, dS/dt = lam_S h_S(E) - d_S S.
        # Linear block (D,N,A,E,S): H = 1/((1+s tau_E)(1+s/d_S)); check every graph mode.
        worst = -np.inf
        tauE = 10.0
        for m in mus:
            Jm = jacobian_block(m, fp, s1730); Bm, bm, cm = Jm[:3, :3], Jm[:3, 3], Jm[3, :3]
            M = np.zeros((5, 5)); M[:3, :3] = Bm
            M[3, 2] = 1.0 / tauE; M[3, 3] = -1.0 / tauE          # E stage receives dA
            M[4, 3] = cm[2]; M[4, 4] = -s1730.d_ASC               # S stage: lam_S h_S'(A*) dE - d_S dS
            M[:3, 4] = bm
            worst = max(worst, lead(M)[0])
        out["sample_1730_with_E_tau10_max_leading_real_all_modes"] = float(worst)
    report["F_linear_spot_checks"] = out


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot", action="store_true", help="write a local diagnostic PNG to output/nonlinear_filtering_audit/")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report, step_rows, scaling_rows = {}, [], []
    p, A0, tau = section_A(report, step_rows)
    section_B(report, p, A0, tau, scaling_rows)
    section_C(report, p, A0)
    section_D(report)
    section_E(report)
    section_F(report)
    import platform, numpy, scipy, sympy, mpmath
    report["environment"] = dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                                 sympy=sympy.__version__, mpmath=mpmath.__version__)
    (OUT / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(OUT / "step_response_P2_doubling.csv", step_rows)
    write_csv(OUT / "amplitude_scaling.csv", scaling_rows)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        LOCAL.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
        t = np.array([r["time"] for r in step_rows])
        ax[0].plot(t, [r["normalised_AS"] for r in step_rows], label="AS (filter after repression)")
        ax[0].plot(t, [r["normalised_AE"] for r in step_rows], label="AE (filter before repression)")
        ax[0].axvline(tau * math.log(2), color="0.6", lw=0.8, ls="--")
        ax[0].set(xlim=(0, 50), xlabel="time after doubled A", ylabel="fraction of final S change"); ax[0].legend(fontsize=7)
        up = [r for r in scaling_rows if r["direction"] == "up"]
        x = [r["dA_over_A0"] for r in up]
        ax[1].loglog(x, [r["abs_peak_mp50"] for r in up], "o-", label="|ΔS| peak")
        ax[1].loglog(x, [r["leading_order_prediction"] for r in up], "--", label="q''ΔA²/8")
        ax[1].loglog(x, [r["bound_M_over_8_dA2"] for r in up], ":", label="MΔA²/8 bound")
        ax[1].set(xlabel="ΔA/A0", ylabel="peak AS−AE difference"); ax[1].legend(fontsize=7)
        fig.savefig(LOCAL / "diagnostic_nonlinear_filtering.png", dpi=150)
    summary = dict(
        fig4B_normalised_grid=report["A_fig4B"]["normalised_max_difference_on_0p1_grid"],
        fig4B_normalised_continuous=report["A_fig4B"]["normalised_max_difference_continuous"],
        fig4B_t_at_max=report["A_fig4B"]["t_at_max"],
        slopes_abs=[round(s["slope"], 4) for s in report["B_amplitude_scaling"]["local_slopes_absolute_up"]],
        slopes_norm=[round(s["slope"], 4) for s in report["B_amplitude_scaling"]["local_slopes_normalised_up"]],
        realisation_network_err=report["D_exact_realisation"]["network_16_cells"]["max_scaled_error_S"],
        eig_AS_AE=report["E_linear_equivalence"]["eig_AS_vs_AE_rel"],
        eig_AES_swap=report["E_linear_equivalence"]["eig_AES_swap_rel"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
