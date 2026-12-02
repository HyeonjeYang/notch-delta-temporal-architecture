"""Pathway resolution at matched static response and matched mean response time.

The ASC stage of the AS model is resolved into n equal linear stages with the
same total mean response time m_1 (Erlang family; model/cascade.py). Every
equilibrium and every DC gain is unchanged. This script writes the linear
analysis to figures/data/pathway_resolution/:

  operating_points.csv   leading pole of all 54 graph modes at P0/P2/P3 for
                         n in N_LIST and the pure-delay limit (Newton-refined)
  lamN_map.csv           dominant linear instability over lam_N x n at P0
  mean_time_map.csv      dominant linear instability over m_1 x n at P2
  near_onset.csv         first-moment law: growth versus (G-1)/(G tau_loop)
  sample_<design>.csv.gz per-point classes and Erlang outcomes for the
                         4000-point reference sample, the ten primary LHS
                         replicates and the five wider-box replicates
  replicates.csv         replicate-level fractions; summary.json

No parameter, equilibrium or sampling design is changed: the designs are the
stored ones in figures/data/ and figures/data/robustness/.
"""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from geometry.graph_spectrum import graph_eigenvalues
from model.cascade import (L0, chain_blocks, classify, dc_gain, delay_roots, leading,
                           peak_gain, plant_entries)
from model.fixed_point import homogeneous_fixed_point
from model.params import P0, NotchDeltaParams

DATA = ROOT/"figures/data"
OUT = DATA/"pathway_resolution"
MUS = np.unique(np.round(graph_eigenvalues(), 10))
K_MU, U_MU = -3.0, 6.0
N_LIST = (1, 2, 3, 4, 6, 8, 16, 32)
POINTS = {"P0": 1.0, "P2": 2.0, "P3": 5.623}
FIELDS = list(NotchDeltaParams.__dataclass_fields__)
TOL = 1e-9


def plant_tau(e):
    """Mean delay of the instantaneous-downstream loop, -L0'(0)/L0(0)."""
    N0 = -e["a31"]*e["a22"] + e["a32"]*e["a21"]
    tr = e["a11"] + e["a22"]; det = e["a11"]*e["a22"] - e["a12"]*e["a21"]
    return -e["a31"]/N0 + 1/e["d_A"] - tr/det


def delay_leading(e, m1, seeds):
    """Rightmost pure-delay root, refined from long-Erlang seeds and a frequency comb."""
    hinf, w = peak_gain(e)
    comb = [complex(np.log(max(hinf[0], 1e-3))/m1, wk) for wk in
            np.linspace(0, max(4*w[0], 8*np.pi/m1), 40)]
    roots = delay_roots(e, m1, list(seeds) + comb)
    roots = roots[roots.imag >= -1e-12]
    k = int(np.argmax(roots.real))
    return roots[k].real, abs(roots[k].imag) if abs(roots[k].imag) > TOL else 0.0


def operating_points():
    rows = []
    for name, lam_N in POINTS.items():
        p = dataclasses.replace(P0, lam_N=lam_N); fp = homogeneous_fixed_point(p)
        m1 = 1/p.d_ASC
        for mu in MUS:
            e = plant_entries(mu, fp, p)
            G = float(dc_gain(e)); hinf, w = peak_gain(e)
            base = dict(point=name, lam_N=lam_N, mu=mu, G=G, hinf=float(hinf[0]), w_peak=float(w[0]),
                        cls=str(classify(G, hinf)[0]), tau_plant=float(plant_tau(e)), m1=m1)
            long = np.linalg.eigvals(chain_blocks(e, m1, 512))
            for n in N_LIST:
                rate, omega = leading(np.linalg.eigvals(chain_blocks(e, m1, n)))
                rows.append(base | dict(n=n, rate=float(rate), omega=float(omega)))
            rate, omega = delay_leading(e, m1, long[np.argsort(-long.real)[:8]])
            rows.append(base | dict(n=np.inf, rate=rate, omega=omega))
    return pd.DataFrame(rows)


def dominant(e_list, m1, n):
    """Dominant growth over modes for one parameter point and depth n."""
    best = (-np.inf, 0.0, np.nan)
    for mu, e in e_list:
        r, w = leading(np.linalg.eigvals(chain_blocks(e, m1, n)))
        if r > best[0]:
            best = (float(r), float(w), mu)
    return best


def regime(rate, omega):
    return "stable" if rate <= 0 else ("oscillatory" if omega > 0 else "stationary")


def lamN_map():
    rows = []
    for lam_N in np.geomspace(1.0, 10.0, 61):
        p = dataclasses.replace(P0, lam_N=lam_N); fp = homogeneous_fixed_point(p)
        es = [(mu, plant_entries(mu, fp, p)) for mu in MUS]
        for n in range(1, 33):
            r, w, mu = dominant(es, 1/p.d_ASC, n)
            rK, wK = leading(np.linalg.eigvals(chain_blocks(es[0][1], 1/p.d_ASC, n)))
            rU, wU = leading(np.linalg.eigvals(chain_blocks(es[-1][1], 1/p.d_ASC, n)))
            rows.append(dict(lam_N=lam_N, n=n, rate=r, omega=w, mu=mu, regime=regime(r, w),
                             K_rate=float(rK), K_omega=float(wK), U_rate=float(rU), U_omega=float(wU),
                             G_K=float(dc_gain(es[0][1])), G_U=float(dc_gain(es[-1][1]))))
    return pd.DataFrame(rows)


def mean_time_map():
    p = dataclasses.replace(P0, lam_N=2.0); fp = homogeneous_fixed_point(p)
    es = [(mu, plant_entries(mu, fp, p)) for mu in MUS]
    rows = []
    for m1 in np.geomspace(0.5, 200.0, 61):
        for n in range(1, 33):
            r, w, mu = dominant(es, m1, n)
            rows.append(dict(m1=m1, n=n, rate=r, omega=w, mu=mu, regime=regime(r, w)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------ global designs

def designs():
    """(design, replicate, parameter frame with equilibrium columns)."""
    P = pd.read_csv(DATA/"global_sample_parameters.csv")
    R = pd.read_csv(DATA/"global_sample_results.csv")
    ref = P[FIELDS].copy()
    ref[["D_star", "N_star", "A_star", "S_star"]] = R[["D_star", "N_star", "A_star", "S_star"]].to_numpy()
    ref["sample_id"] = P.sample_id
    out = [("reference", 0, ref)]
    for path in sorted((DATA/"robustness").glob("primary-n4000-seed*.csv.gz")) + \
            sorted((DATA/"robustness").glob("wide-n4000-seed*.csv.gz")):
        df = pd.read_csv(path)
        out.append((path.name.split("-")[0], int(path.name.split("seed")[1].split(".")[0]), df))
    return out


def sample_outcomes(job):
    design, seed, df = job
    t0 = time.time()
    fp = df[["D_star", "N_star", "A_star", "S_star"]].to_numpy().T[:, :, None]
    pars = {k: df[k].to_numpy()[:, None] for k in FIELDS}
    e = plant_entries(MUS[None, :], fp, pars)
    G = dc_gain(e)
    hinf = peak_gain({k: v.ravel() for k, v in e.items()})[0].reshape(G.shape)
    cls = classify(G, hinf)
    m1 = 1/df["d_ASC"].to_numpy()
    kK, kU = int(np.flatnonzero(np.isclose(MUS, K_MU))[0]), int(np.flatnonzero(np.isclose(MUS, U_MU))[0])
    out = pd.DataFrame(dict(design=design, seed=seed, point=np.arange(len(df)),
                            G_K=G[:, kK], hinf_K=hinf[:, kK], cls_K=cls[:, kK],
                            G_U=G[:, kU], hinf_U=hinf[:, kU], cls_U=cls[:, kU],
                            any_I=(cls == "I").any(1), any_III=(cls == "III").any(1),
                            neg_III=((cls == "III") & (G < 0)).any(1), pos_III=((cls == "III") & (G > 0)).any(1),
                            n_III=(cls == "III").sum(1), robust_stable=(cls == "II").all(1),
                            tau_plant_K=plant_tau({k: v[:, kK] for k, v in e.items()}), m1=m1))
    active = cls != "II"
    idx_pt, idx_mu = np.nonzero(active)
    sub = {k: np.broadcast_to(v, G.shape)[idx_pt, idx_mu] for k, v in e.items()}
    for n in N_LIST:
        rate = np.full(G.shape, -np.inf); omega = np.zeros(G.shape)
        for lo in range(0, len(idx_pt), 10000):
            sl = slice(lo, lo + 10000)
            J = chain_blocks({k: v[sl] for k, v in sub.items()}, m1[idx_pt[sl]], n)
            r, w = leading(np.linalg.eigvals(J), TOL)
            rate[idx_pt[sl], idx_mu[sl]] = r; omega[idx_pt[sl], idx_mu[sl]] = w
        k = np.argmax(rate, axis=1); rows = np.arange(len(df))
        top, topw = rate[rows, k], omega[rows, k]
        negfb = np.where(G < 0, rate, -np.inf).max(1)
        out[f"rate_n{n}"] = np.where(np.isfinite(top), top, np.nan)
        out[f"omega_n{n}"] = topw
        out[f"mu_n{n}"] = MUS[k]
        out[f"K_rate_n{n}"] = np.where(active[:, kK], rate[:, kK], np.nan)
        out[f"K_omega_n{n}"] = omega[:, kK]
        out[f"negfb_rate_n{n}"] = np.where(np.isfinite(negfb), negfb, np.nan)
    print(f"{design} {seed}: {len(df)} points, {active.sum()} active modes, {time.time()-t0:.0f}s", flush=True)
    return out


def summarise(frame):
    rows = []
    for (design, seed), g in frame.groupby(["design", "seed"], sort=False):
        n = len(g); r = dict(design=design, seed=seed, n=n,
                             K_I=(g.cls_K == "I").mean(), K_II=(g.cls_K == "II").mean(), K_III=(g.cls_K == "III").mean(),
                             robust_stable=g.robust_stable.mean(), any_III=g.any_III.mean(), neg_III=g.neg_III.mean())
        unst1 = g.rate_n1 > 0
        r["AS_unstable"] = unst1.mean()
        r["AS_stable_neg_III"] = (~unst1 & g.neg_III).mean()
        r["patterning_neg_III"] = (g.cls_K.eq("I") & g.neg_III).sum()/max(g.cls_K.eq("I").sum(), 1)
        for nn in N_LIST:
            unst = g[f"rate_n{nn}"] > 0
            osc = unst & (g[f"omega_n{nn}"] > 0)
            r[f"unstable_n{nn}"] = unst.mean()
            r[f"osc_dominant_n{nn}"] = osc.mean()
            # Among K-stationary patterning points of the coarse-grained model.
            base = (g.rate_n1 > 0) & (g.omega_n1 == 0) & np.isclose(g.mu_n1, K_MU)
            r[f"switch_to_osc_n{nn}"] = (base & osc).sum()/max(base.sum(), 1)
            r[f"negfb_unstable_given_K_I_n{nn}"] = ((g[f"negfb_rate_n{nn}"] > 0) & g.cls_K.eq("I")).sum()/max(g.cls_K.eq("I").sum(), 1)
            r[f"newly_unstable_n{nn}"] = (unst & ~unst1).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def near_onset(frame):
    """First-moment law on K-mode class I points of the reference/primary designs."""
    g = frame[(frame.cls_K == "I") & frame.design.isin(["reference", "primary"])].copy()
    g["tau_loop"] = g.tau_plant_K + g.m1
    g["first_moment"] = (g.G_K - 1)/(g.G_K*g.tau_loop)
    keep = ["design", "seed", "point", "G_K", "tau_plant_K", "m1", "tau_loop", "first_moment"] + \
        [f"K_rate_n{n}" for n in N_LIST] + [f"K_omega_n{n}" for n in N_LIST]
    return g[keep]


def main(argv=None):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ops = operating_points(); ops.to_csv(OUT/"operating_points.csv", index=False)
    print(f"operating points {time.time()-t0:.0f}s", flush=True)
    lamN_map().to_csv(OUT/"lamN_map.csv", index=False)
    mean_time_map().to_csv(OUT/"mean_time_map.csv", index=False)
    print(f"maps {time.time()-t0:.0f}s", flush=True)
    jobs = designs()
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        frames = list(pool.map(sample_outcomes, jobs))
    for (design, seed, _), f in zip(jobs, frames):
        f.to_csv(OUT/f"sample_{design}_{seed}.csv.gz", index=False)
    frame = pd.concat(frames, ignore_index=True)
    reps = summarise(frame); reps.to_csv(OUT/"replicates.csv", index=False)
    near_onset(frame).to_csv(OUT/"near_onset.csv.gz", index=False)
    summary = dict(n_list=list(N_LIST), modes=int(len(MUS)), elapsed_seconds=time.time()-t0)
    for design, g in reps.groupby("design", sort=False):
        block = {}
        for col in g.columns.drop(["design", "seed", "n"]):
            v = g[col].to_numpy(float)
            half = 1.96*v.std(ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0.0
            block[col] = dict(mean=float(v.mean()), ci95=[float(v.mean()-half), float(v.mean()+half)],
                              min=float(v.min()), max=float(v.max()), replicates=int(len(v)))
        summary[design] = block
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    ref = reps[reps.design == "reference"].iloc[0]
    print(f"reference: K classes I/II/III = {ref.K_I:.4f}/{ref.K_II:.4f}/{ref.K_III:.4f}; "
          f"robustly stable {ref.robust_stable:.4f}; negative-feedback III {ref.neg_III:.4f}")
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
