"""Frozen matched E(spl)/ASC comparison: spectra, paired patches and interventions."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[key] = "1"
import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from model.params import P0, NotchDeltaParams
from model.equations import hill_D, hill_ASC, dhillS_dA
from model.fixed_point import homogeneous_fixed_point
from scripts.reviewer_models import adjacency
from scripts.reviewer_protocol import sha
from scripts.cluster_selection import (SEEDS, SIDE, BACKGROUND, OUT as CLUSTER,
    patch, molecular_states, confirmation, kernel_hash as cluster_kernel)
from scripts.espl_models import NVAR, initial_state, unpack, rhs, jacobian, integrate, mode_block, loop
from stability.mode_scan import UNIQUE_MU
OUT = ROOT/"figures/data/espl_comparison"


def protocol():
    return dict(version=1,
        scope="Normalised effective E(spl)-like repressor, not calibrated protein expression, transcriptional onset, reporter kinetics or fate commitment",
        models={"AS":"original D,N,A,S; E=A", "AES":"D,N,A,E,S; tauE*Edot=A-E; Sdot=lamS*m*hS(E)-dS*S",
                "AE":"D,N,A,E; S=m*lamS/dS*hS(E)", "DNA":"original D,N,A; E=A; S=m*lamS/dS*hS(A)"},
        static_control="At every equilibrium E=A; compensated lamS,dS keep lamS/dS fixed. All equilibrium sets, DC loops and stationary zero-pole boundaries shared, not necessarily other stability boundaries",
        parameters="P2 lamN2 and P3 lamN5.623; otherwise P0, tauS10 unless stated; positive mediator has unit DC gain",
        patch="existing 9x9 periodic graph, all six contacts, centre+six neighbours; outside competence0.02; centre production1+b; same imposed field as Note12",
        primary=dict(biases=[0., .5, 2.], seeds=list(SEEDS), models=["AS", "DNA", "AES tauE1", "AES tauE10", "AES tauE40", "AE tauE10"], runs=288,
                     reused_references=96, new_trajectories=192),
        allocation=dict(bias=.5, seeds=list(SEEDS[:4]), tauS=[2.5, 40.], tauE=[1., 10., 40.], model="AES", runs=48,
                        note="tauS10 slice already in primary; swapped (tauS,tauE)=(10,40)/(40,10) has identical linear loops"),
        fast_limit=dict(points=["P2", "P3"], bias=.5, seed=SEEDS[0], tauE=.01, tauS=10., runs=2),
        initial="same Note12 PCG64(seed) centred/max-normalised relative1e-4 D,N,A fields about low-competence equilibrium; E=A; S=m*Sq(A); initial E is equilibrated, not fit",
        solver=dict(method="BDF analytic sparse Jacobian", rtol=1e-9, atol=1e-12, max_step=.5, record=.5, horizon=600.,
                    blockade="exact decoupled A and driven E during eta0; no clipping; known first sample recorded exactly"),
        readout=dict(primary="unchanged Note12 candidate hD(S)>=q and hS(A)>=q, suppressed both<=1-q",
                     secondary="effector-aware rule replaces A by E; always retain both rules",
                     q=[.7,.8,.9], dwell=[5.,10.,20.], main=[.8,10.],
                     semantics="same identity throughout dwell, confirmation at interval end on recorded grid; never-confirmed censored; later loss retained; no differentiation label"),
        numerical=dict(cases="first seed at both points, all three biases, AES tauE1/10/40 and AE tauE10:24 cases",
                       checks="each independently repeated to600 with tight BDF and Radau rtol1e-11 atol1e-14 max_step0.25; compare complete recorded D/N/A/E/S fields and both confirmation rules", extra_trajectories=48),
        withdrawal=dict(cases="first seed, bias0.5, both points, AES tauE1/10/40 and AE tauE10:8 cases",
                        intervention="eta0 for100 then eta1 for200 at fixed times, retaining receptor/ligand binding and imposed positional cue", extra_segments=16),
        linear=dict(axis="81 logarithmic lamN points 0.8..8", modes="all54 distinct 24x24 graph eigenvalues including uniform6",
                    models="AS,DNA,AES tauE0.01/0.1/1/10/40,AE tauE=tauS",
                    checks="all DC loops, Schur and characteristic identities; P0/P2/P3/sample1730 mu-3 and6 Nyquist counts on4000 and8000 positive frequencies, direct poles and open-loop plant stability",
                    allocation="P0/P2/P3 x tauS2.5/10/40 x tauE1/10/40 x all modes",
                    clamped_input="P2 externally clamped A steps1.001/1.2/2, exact responses AS vs AE at tauE=tauS10; tauE/tauS swapped AES linear identity"),
        endpoints="all24 selected numerical cases: complete dense own-endpoint poles and static Schur vs DNA at same D,N,A,E=A,S=Sq(A); interpret stability only if actual endpoint residual<1e-7; nonstationary endpoints retained",
        outcome_policy="retain every outcome including multiple candidates, transient confirmation, nonstationary endpoints and failed numerical checks; no biological rate calibration or forced single winner")


def freeze():
    OUT.mkdir(parents=True, exist_ok=True); path = OUT/"protocol.json"
    value = protocol()
    if path.exists() and json.loads(path.read_text()) != value: raise RuntimeError("frozen E(spl) protocol changed")
    if not path.exists(): path.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")


def kernel_hash():
    paths = [Path(__file__).resolve(), ROOT/"scripts/espl_models.py", ROOT/"scripts/cluster_selection.py", ROOT/"scripts/reviewer_models.py"]
    for folder in ("model", "geometry", "control", "stability"): paths.extend((ROOT/folder).glob("*.py"))
    source = "".join(p.relative_to(ROOT).as_posix()+"\0"+p.read_text(encoding="utf-8")+"\0" for p in sorted(set(paths)))
    return hashlib.sha256(source.encode()).hexdigest()


def parameters(point, tau_S=10.):
    alpha = (1/P0.d_ASC)/tau_S
    return dataclasses.replace(P0, lam_N=2. if point == "P2" else 5.623,
                               lam_ASC=P0.lam_ASC*alpha, d_ASC=P0.d_ASC*alpha)


def specs():
    configs = [("AS", 0.), ("DNA", 0.), ("AES", 1.), ("AES", 10.), ("AES", 40.), ("AE", 10.)]
    for point in ("P2", "P3"):
        for bias in (0., .5, 2.):
            for seed in SEEDS:
                for model, tau in configs:
                    yield dict(group="primary", point=point, bias=bias, seed=seed, model=model, tau_E=tau, tau_S=10.)
        for tau_S in (2.5, 40.):
            for tau_E in (1., 10., 40.):
                for seed in SEEDS[:4]:
                    yield dict(group="allocation", point=point, bias=.5, seed=seed, model="AES", tau_E=tau_E, tau_S=tau_S)
        yield dict(group="fast_limit", point=point, bias=.5, seed=SEEDS[0], model="AES", tau_E=.01, tau_S=10.)


def name(s): return "_".join(str(s[k]) for k in ("group", "point", "bias", "seed", "model", "tau_E", "tau_S"))


def reference(s):
    model = "full" if s["model"] == "AS" else "DNA"
    return CLUSTER/"cases"/f"primary_{s['point']}_7_{s['bias']}_{s['seed']}_{model}_1.0_1.0.npz"


def starting_fields(s, p, m):
    fp = homogeneous_fixed_point(dataclasses.replace(p, lam_ASC=p.lam_ASC*BACKGROUND))
    xi = np.random.Generator(np.random.PCG64(s["seed"])).uniform(-1, 1, (3, SIDE*SIDE))
    xi -= xi.mean(axis=1, keepdims=True); xi /= abs(xi).max(axis=1, keepdims=True)
    return initial_state(fp[:3, None]*(1+1e-4*xi), p, m, s["model"]), fp


def measured(fields, p, m, model, ids):
    # Vectorise in time while retaining the channel-first unpack convention.
    f = fields.transpose(1, 0, 2).reshape(NVAR[model], -1)
    mm = np.broadcast_to(m, (len(fields), len(m))).ravel()
    values = unpack(f, p, mm, model)
    return {key: val.reshape(len(fields), -1)[:, ids] for key, val in zip(("D", "N", "A", "E", "S"), values)}


def readouts(times, signals, p):
    rows = []
    for obs, mediator in (("NICD", "A"), ("effector", "E")):
        for high in (.7, .8, .9):
            identity, counts, suppressed = molecular_states(signals["S"], signals[mediator], p, high)
            for dwell in (5., 10., 20.):
                t, who, lost = confirmation(times, identity, dwell)
                rows.append(dict(observation=obs, high=high, dwell=dwell, confirmation_time=t,
                    winner=who, later_loss=lost, final_single=bool(identity[-1] >= 0),
                    final_winner=int(identity[-1]), final_candidates=int(counts[-1]), final_suppressed=int(suppressed[-1])))
    return rows


def residual(final, p, W, m, model, tau):
    f = rhs(600, final.ravel(), p, W, m, model, tau).reshape(final.shape)
    return float(np.max(abs(f)/np.maximum(1., abs(final))))


def run(s, kernel, reuse=False):
    path = OUT/"cases"/(name(s)+".npz"); meta_path = path.with_suffix(".json")
    if reuse and path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["kernel_sha256"] != kernel or meta["npz_sha256"] != sha(path): raise RuntimeError("stale E case")
        if meta.get("reference_path") and sha(ROOT/meta["reference_path"]) != meta["reference_sha256"]: raise RuntimeError("changed reference")
        return meta["summary"], meta["readouts"]
    start = time.perf_counter(); p = parameters(s["point"], s["tau_S"])
    ids, m, coords = patch(7, s["bias"]); W = adjacency((SIDE, SIDE)); initial, fp = starting_fields(s, p, m)
    provenance = {}; solver = {}
    if s["model"] in ("AS", "DNA"):
        src = reference(s); old = json.loads(src.with_suffix(".json").read_text())
        if old["kernel_sha256"] != cluster_kernel() or old["npz_sha256"] != sha(src): raise RuntimeError("stale Note12 reference")
        z = np.load(src); np.testing.assert_array_equal(initial, z["initial"])
        signals = {key: z["cluster_"+key] for key in ("D", "A", "S")}; signals["E"] = signals["A"]
        times, final = z["times"], z["final"]
        provenance = dict(reference_path=src.relative_to(ROOT).as_posix(), reference_sha256=sha(src))
        minimum = float(old["summary"]["min_concentration"])
    else:
        fields, times, solver = integrate(initial, p, W, m, s["model"], s["tau_E"])
        signals = measured(fields, p, m, s["model"], ids); final = fields[-1]; minimum = float(fields.min())
    rows = readouts(times, signals, p)
    summary = dict(**s, name=name(s), reused_reference=bool(provenance), elapsed_seconds=time.perf_counter()-start,
                   endpoint_scaled_rhs=residual(final, p, W, m, s["model"], s["tau_E"]), min_concentration=minimum, **solver)
    np.savez_compressed(path, times=times, initial=initial, final=final, fp=fp, competence=m,
                        cluster_ids=ids, coords=coords, **{"cluster_"+k: v for k, v in signals.items()})
    meta_path.write_text(json.dumps(dict(kernel_sha256=kernel, npz_sha256=sha(path), summary=summary, readouts=rows, **provenance), indent=2)+"\n", encoding="utf-8")
    main = next(r for r in rows if r["observation"] == "NICD" and r["high"] == .8 and r["dwell"] == 10.)
    print(name(s), "t=", main["confirmation_time"], "candidates=", main["final_candidates"], flush=True)
    return summary, rows


def controls(s, kernel, reuse=False):
    src = OUT/"cases"/(name(s)+".npz"); path = OUT/"controls"/(name(s)+".npz"); mp = path.with_suffix(".json")
    if reuse and path.exists() and mp.exists():
        meta = json.loads(mp.read_text())
        if meta["kernel_sha256"] != kernel or meta["source_sha256"] != sha(src) or meta["npz_sha256"] != sha(path): raise RuntimeError("stale E controls")
        return meta["summary"]
    z = np.load(src); p = parameters(s["point"], s["tau_S"]); W = adjacency((SIDE, SIDE)); m, ids = z["competence"], z["cluster_ids"]
    source_rows = json.loads(src.with_suffix(".json").read_text())["readouts"]
    initial = z["initial"]; model, tau = s["model"], s["tau_E"]
    baseline, times, _ = integrate(initial, p, W, m, model, tau)
    base_signals = measured(baseline, p, m, model, ids)
    np.testing.assert_allclose(baseline[-1], z["final"], rtol=1e-12, atol=1e-13)
    result = dict(**s, name=name(s)); arrays = {}
    for method in ("BDF", "Radau"):
        fields, t, _ = integrate(initial, p, W, m, model, tau, tight=True, method=method, max_step=.25)
        signals = measured(fields, p, m, model, ids); rows = readouts(t, signals, p)
        delta = fields-baseline
        result[method+"_max_scaled_trajectory_error"] = float(np.max(abs(delta)/np.maximum(1., abs(fields))))
        result[method+"_relative_endpoint_error"] = float(np.linalg.norm(delta[-1])/np.linalg.norm(fields[-1]))
        mismatches = []; time_errors = []
        for a, b in zip(source_rows, rows):
            mismatches.append((np.isnan(a["confirmation_time"]) != np.isnan(b["confirmation_time"])) or
                              a["final_candidates"] != b["final_candidates"] or a["later_loss"] != b["later_loss"] or
                              a["winner"] != b["winner"] or a["final_winner"] != b["final_winner"])
            if np.isfinite(a["confirmation_time"]) and np.isfinite(b["confirmation_time"]):
                time_errors.append(abs(a["confirmation_time"]-b["confirmation_time"]))
        result[method+"_readout_disagreements"] = int(sum(mismatches))
        result[method+"_max_confirmation_difference"] = max(time_errors, default=0.)
        arrays[method+"_times"] = t
        for k, v in signals.items(): arrays[method+"_"+k] = v
        arrays[method+"_final"] = fields[-1]
    # Complete actual endpoint spectrum; a small residual is required for a stability interpretation.
    final = z["final"]; J = jacobian(final.ravel(), p, W, m, model, tau).toarray(); c = SIDE*SIDE
    poles = np.linalg.eigvals(J); arrays["endpoint_poles"] = poles
    result["endpoint_scaled_rhs"] = residual(final, p, W, m, model, tau)
    result["endpoint_leading_real"] = float(poles.real.max())
    # Map to the common equilibrium manifold before testing static elimination.
    matched = initial_state(final[:3], p, m, model)
    M = jacobian(matched.ravel(), p, W, m, model, tau).toarray()
    R = M[:3*c, :3*c]-M[:3*c, 3*c:]@np.linalg.solve(M[3*c:, 3*c:], M[3*c:, :3*c])
    dna = jacobian(final[:3].ravel(), p, W, m, "DNA").toarray()
    result["static_schur_relative_error"] = float(np.max(abs(R-dna))/max(1., np.max(abs(dna))))
    result["endpoint_E_A_max_difference"] = float(np.max(abs(unpack(final, p, m, model)[3]-final[2])))
    if s["bias"] == .5:
        off, t, _ = integrate(final, p, W, m, model, tau, eta=0., end=100.)
        restored, tr, _ = integrate(off[-1], p, W, m, model, tau, eta=1., end=200.)
        for prefix, f, tt in (("off", off, t), ("restored", restored, tr)):
            signals = measured(f, p, m, model, ids); arrays[prefix+"_times"] = tt
            for k, v in signals.items(): arrays[prefix+"_"+k] = v
            arrays[prefix+"_final"] = f[-1]
            rr = readouts(tt, signals, p)
            for r in rr:
                if r["high"] == .8 and r["dwell"] == 10.:
                    for key in ("final_candidates", "final_winner", "confirmation_time", "later_loss"):
                        result[prefix+"_"+r["observation"]+"_"+key] = r[key]
    np.savez_compressed(path, **arrays)
    mp.write_text(json.dumps(dict(kernel_sha256=kernel, source_sha256=sha(src), npz_sha256=sha(path), summary=result), indent=2)+"\n", encoding="utf-8")
    print("controls", name(s), flush=True)
    return result


def linear_analysis():
    configs = [("AS", 0.), ("DNA", 0.)]+[("AES", x) for x in (.01, .1, 1., 10., 40.)]+[("AE", 10.)]
    rows = []; poles = []; max_dc = 0.; max_det = 0.; max_sim = 0.
    for lam in np.geomspace(.8, 8., 81):
        p = dataclasses.replace(P0, lam_N=lam); fp = homogeneous_fixed_point(p)
        for model, tau in configs:
            for mu in UNIQUE_MU:
                J = mode_block(mu, fp, p, model, tau); ev = np.linalg.eigvals(J); lead = ev[np.argmax(ev.real)]
                dc = float(loop(0., mu, fp, p, model, tau).real)
                dc_ref = float(loop(0., mu, fp, p, "AS").real); max_dc = max(max_dc, abs(dc-dc_ref))
                rows.append(dict(lam_N=lam, model=model, tau_E=tau, tau_S=10., mu=mu,
                    gain=dc, leading_real=lead.real, leading_imag=abs(lead.imag), n_rhp=int(sum(ev.real>1e-9))))
                poles.extend(dict(lam_N=lam, model=model, tau_E=tau, mu=mu, re=e.real, im=e.imag) for e in ev)
                z = .37+.29j; plant = mode_block(mu, fp, p, "AS")[:3, :3]
                factors = np.linalg.det(z*np.eye(3)-plant)
                if model in ("AS", "AES"): factors *= z+p.d_ASC
                if model in ("AES", "AE"): factors *= z+1/tau
                actual = np.linalg.det(z*np.eye(len(J))-J)
                predicted = factors*(1-loop(z, mu, fp, p, model, tau))
                max_det = max(max_det, float(abs(actual-predicted)/max(1., abs(actual))))
                if model == "AE":
                    q = p.lam_ASC/p.d_ASC*dhillS_dA(fp[2], p); T = np.diag([1., 1., 1., 1/q])
                    old = mode_block(mu, fp, p, "AS")
                    max_sim = max(max_sim, float(np.max(abs(J-T@old@np.linalg.inv(T)))/max(1., np.max(abs(J)))))
    pd.DataFrame(rows).to_csv(OUT/"mode_scan.csv", index=False)
    pd.DataFrame(poles).to_csv(OUT/"mode_poles.csv", index=False)
    alloc = []
    for point, lam in (("P0", 1.), ("P2", 2.), ("P3", 5.623)):
        for ts in (2.5, 10., 40.):
            alpha = 10/ts; p = dataclasses.replace(P0, lam_N=lam, lam_ASC=P0.lam_ASC*alpha, d_ASC=P0.d_ASC*alpha)
            fp = homogeneous_fixed_point(p)
            for te in (1., 10., 40.):
                for mu in UNIQUE_MU:
                    ev = np.linalg.eigvals(mode_block(mu, fp, p, "AES", te)); lead = ev[np.argmax(ev.real)]
                    alloc.append(dict(point=point, tau_S=ts, tau_E=te, mu=mu, gain=float(loop(0, mu, fp, p, "AES", te).real),
                                      leading_real=lead.real, leading_imag=abs(lead.imag), n_rhp=int(sum(ev.real>1e-9))))
    pd.DataFrame(alloc).to_csv(OUT/"allocation_spectra.csv", index=False)
    # Independent winding counts at specified examples, with frequency-grid refinement.
    pars = pd.read_csv(ROOT/"figures/data/global_sample_parameters.csv", float_precision="round_trip").set_index("sample_id")
    sample = NotchDeltaParams(**{k: float(pars.loc[1730, k]) for k in NotchDeltaParams.__dataclass_fields__})
    examples = [("P0", P0), ("P2", parameters("P2")), ("P3", parameters("P3")), ("sample1730", sample)]
    nyq = []; curves = []
    for label, p in examples:
        fp = homogeneous_fixed_point(p)
        for model, tau0 in configs:
            tau = 1/p.d_ASC if model == "AE" else tau0
            for mu in (-3., 6.):
                J = mode_block(mu, fp, p, model, tau); ev = np.linalg.eigvals(J)
                plant = mode_block(mu, fp, p, "AS")[:3, :3]
                plant_max = float(np.linalg.eigvals(plant).real.max())
                counts = []; min_dist = []; phase = []
                for n in (4000, 8000):
                    scale = max(1., float(abs(ev).max()))
                    wp = scale*np.logspace(-9, 5, n); w = np.r_[-wp[::-1], 0., wp]
                    values = loop(1j*w, mu, fp, p, model, tau); f = 1-values
                    counts.append(int(round(-(np.unwrap(np.angle(f))[-1]-np.unwrap(np.angle(f))[0])/(2*np.pi))))
                    min_dist.append(float(abs(f).min())); phase.append(float(abs(np.angle(f[1:]/f[:-1])).max()))
                nrhp = int(sum(ev.real>1e-9))
                if counts != [nrhp, nrhp] or plant_max >= 0 or max(phase) > .2:
                    raise RuntimeError(f"unresolved Nyquist check {label} {model} {tau} {mu}")
                nyq.append(dict(point=label, model=model, tau_E=tau, tau_S=1/p.d_ASC, mu=mu, gain=float(loop(0, mu, fp, p, model, tau).real),
                    n_rhp=nrhp, winding_4000=counts[0], winding_8000=counts[1], min_distance_to_1=min(min_dist), max_phase_increment=max(phase), plant_leading_real=plant_max))
                if mu == -3.:
                    w = np.r_[0., np.geomspace(1e-5, 1e3, 1600)]; v = loop(1j*w, mu, fp, p, model, tau)
                    curves.extend(dict(point=label, model=model, tau_E=tau, omega=ww, re=vv.real, im=vv.imag) for ww, vv in zip(w, v))
    pd.DataFrame(nyq).to_csv(OUT/"nyquist_checks.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT/"nyquist_curves.csv", index=False)
    critical = brentq(lambda lam: loop(0., -3., homogeneous_fixed_point(dataclasses.replace(P0, lam_N=lam)), dataclasses.replace(P0, lam_N=lam), "AS").real-1., 1., 2., xtol=1e-13)
    p = parameters("P2"); fp = homogeneous_fixed_point(p); t = np.arange(0, 80.01, .1); response = []; clamp = []
    for factor in (1.001, 1.2, 2.):
        a0 = fp[2]; a1 = a0*factor; sq = lambda a: p.lam_ASC/p.d_ASC*hill_ASC(a, p)
        sa = sq(a1)+(sq(a0)-sq(a1))*np.exp(-p.d_ASC*t)
        e = a1+(a0-a1)*np.exp(-p.d_ASC*t); se = sq(e)
        prod_a = p.lam_D*hill_D(sa, p); prod_e = p.lam_D*hill_D(se, p)
        dS = abs(sq(a1)-sq(a0)); dD = abs(p.lam_D*hill_D(sq(a1), p)-p.lam_D*hill_D(sq(a0), p))
        clamp.append(dict(factor=factor, normalised_S_max_difference=float(abs(sa-se).max()/dS), normalised_production_max_difference=float(abs(prod_a-prod_e).max()/dD)))
        response.extend(dict(factor=factor, time=tt, AS_S=x, AE_S=y, AS_E=a1, AE_E=ee,
                             AS_production=pa, AE_production=pe) for tt, x, y, ee, pa, pe in zip(t, sa, se, e, prod_a, prod_e))
    pd.DataFrame(response).to_csv(OUT/"clamped_A.csv", index=False); pd.DataFrame(clamp).to_csv(OUT/"clamped_summary.csv", index=False)
    swapped = 0.
    for mu in UNIQUE_MU:
        w = 1j*np.geomspace(1e-5, 3e2, 100)
        p40 = dataclasses.replace(p, lam_ASC=p.lam_ASC*.25, d_ASC=p.d_ASC*.25)
        fp40 = homogeneous_fixed_point(p40)
        swapped = max(swapped, float(abs(loop(w, mu, fp, p, "AES", 40.)-loop(w, mu, fp40, p40, "AES", 10.)).max()))
    evidence = dict(critical_lam_N=critical, max_DC_difference=max_dc, max_characteristic_relative_error=max_det,
        max_AS_AE_similarity_relative_error=max_sim, max_swapped_linear_loop_difference=swapped,
        nyquist_examples=len(nyq), nyquist_disagreements=0, clamped_steps=clamp)
    (OUT/"linear_summary.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    print("linear", json.dumps(evidence), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-only", action="store_true"); parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--workers", type=int, default=4); args = parser.parse_args(); freeze()
    if args.protocol_only: print("E(spl) protocol frozen"); return
    for folder in ("cases", "controls"): (OUT/folder).mkdir(exist_ok=True)
    all_specs = list(specs())
    if len(all_specs) != 338 or len({name(s) for s in all_specs}) != 338: raise RuntimeError("E case count")
    kernel = kernel_hash(); linear_analysis()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(partial(run, kernel=kernel, reuse=args.reuse), all_specs))
    runs = pd.DataFrame([x[0] for x in results]); runs.to_csv(OUT/"runs.csv", index=False)
    read = pd.DataFrame([dict(**s, **r) for s, rr in results for r in rr]); read.to_csv(OUT/"readouts.csv", index=False)
    main_read = read[(read.high == .8)&(read.dwell == 10.)]; groups = []
    keys = ["group", "point", "bias", "model", "tau_E", "tau_S", "observation"]
    for key, g in main_read.groupby(keys):
        finite = g.confirmation_time.dropna()
        groups.append(dict(zip(keys, key), runs=len(g), n_confirmed=len(finite), n_final_single=int(g.final_single.sum()),
            n_later_loss=int(g.later_loss.sum()), median_confirmation=float(finite.median()) if len(finite) else np.nan,
            final_candidates_min=int(g.final_candidates.min()), final_candidates_max=int(g.final_candidates.max())))
    pd.DataFrame(groups).to_csv(OUT/"groups.csv", index=False)
    selected = [s for s in all_specs if s["group"] == "primary" and s["seed"] == SEEDS[0] and s["model"] in ("AES", "AE")]
    if len(selected) != 24: raise RuntimeError("numerical control count")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checks = list(pool.map(partial(controls, kernel=kernel, reuse=args.reuse), selected))
    pd.DataFrame(checks).to_csv(OUT/"controls.csv", index=False)
    summary = dict(kernel_sha256=kernel, case_records=len(runs), reused_references=int(runs.reused_reference.sum()),
        new_primary_allocation_fast_runs=int((~runs.reused_reference).sum()), numerical_cases=len(checks),
        tighter_solver_runs=48, withdrawal_segments=16, protocol_sha256=sha(OUT/"protocol.json"),
        min_concentration=float(runs.min_concentration.min()), max_scaled_endpoint_rhs=float(runs.endpoint_scaled_rhs.max()))
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8"); print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__": main()
