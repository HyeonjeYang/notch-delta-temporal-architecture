"""Disclosed post-result horizon and fast-mediator convergence checks."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[key] = "1"
import argparse
import hashlib
import json
import sys
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scripts.espl_models import integrate, jacobian
from scripts.espl_comparison import (OUT, SEEDS, SIDE, parameters, specs, name, kernel_hash,
    starting_fields, measured, readouts, residual)
from scripts.reviewer_models import adjacency
from scripts.reviewer_protocol import sha
from scripts.cluster_selection import patch


def protocol():
    return dict(version=1, timing="post-result; fixed after finding80 endpoints with scaled drift>=1e-7 at600 and tauE0.01 finite-trajectory discrepancies, before extended runs",
        continuation="every original case with endpoint_scaled_rhs>=1e-7:80, all AES; continue stored actual state from600 to2400, no reset; same BDF settings and0.5 grid",
        primary_policy="original horizon600 and its readouts remain primary; report extended outcomes separately, retain every failure and nonstationary endpoint",
        long_numerical="first seed,bias0.5,P2/P3, AES(tauS10,tauE40) and AES(tauS40,tauE40):4 independent tight Radau continuations from identical stored600 state, rtol1e-11 atol1e-14 max_step0.25; compare recorded whole fields and both readouts",
        fast_limit="P2/P3,bias0.5,first seed,tauS10,tauE0.001/0.0001:4 fresh full-horizon cases, same fields and production BDF; compare stored clusterD/A/S to AS references and0.01 cases",
        endpoints="complete own-endpoint405-pole spectra for all80 continuations; stability interpreted only if final scaled drift<1e-7",
        evidence="store frozen input CSV/source hashes, continuation fields, all readouts, endpoint spectra, independent checks; no unchanged equilibrium label assigned to a drifting state")


def followup_kernel(): return hashlib.sha256((kernel_hash()+Path(__file__).read_text(encoding="utf-8")).encode()).hexdigest()


def freeze():
    OUT.mkdir(exist_ok=True); p = OUT/"long_horizon_protocol.json"; value = protocol()
    if p.exists() and json.loads(p.read_text()) != value: raise RuntimeError("changed horizon protocol")
    if not p.exists(): p.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")


def continuation(s, kernel, reuse=False):
    src = OUT/"cases"/(name(s)+".npz"); target = OUT/"long_horizon"/(name(s)+".npz"); mp = target.with_suffix(".json")
    if reuse and target.exists() and mp.exists():
        meta = json.loads(mp.read_text())
        if meta["kernel_sha256"] != kernel or meta["source_sha256"] != sha(src) or meta["npz_sha256"] != sha(target): raise RuntimeError("changed long case")
        return meta["summary"], meta["readouts"]
    z = np.load(src); p = parameters(s["point"], s["tau_S"]); W = adjacency((SIDE, SIDE)); m, ids = z["competence"], z["cluster_ids"]
    fields, t, _ = integrate(z["final"], p, W, m, s["model"], s["tau_E"], end=1800.)
    signals = measured(fields, p, m, s["model"], ids)
    times = np.r_[z["times"], 600+t[1:]]
    combined = {key: np.concatenate([z["cluster_"+key], val[1:]]) for key, val in signals.items()}
    rows = readouts(times, combined, p)
    result = dict(**s, name=name(s), extended_horizon=2400., endpoint_scaled_rhs=residual(fields[-1], p, W, m, s["model"], s["tau_E"]))
    poles = np.linalg.eigvals(jacobian(fields[-1].ravel(), p, W, m, s["model"], s["tau_E"]).toarray())
    result["endpoint_leading_real"] = float(poles.real.max())
    arrays = dict(times=times, final=fields[-1], endpoint_poles=poles, **{"cluster_"+k: v for k, v in combined.items()})
    selected = s["seed"] == SEEDS[0] and s["bias"] == .5 and s["tau_E"] == 40. and s["tau_S"] in (10., 40.)
    if selected:
        tight, tt, _ = integrate(z["final"], p, W, m, s["model"], s["tau_E"], end=1800., method="Radau", tight=True, max_step=.25)
        sig2 = measured(tight, p, m, s["model"], ids)
        comb2 = {key: np.concatenate([z["cluster_"+key], val[1:]]) for key, val in sig2.items()}
        rr = readouts(times, comb2, p)
        result["Radau_scaled_trajectory_error"] = float(np.max(abs(tight-fields)/np.maximum(1., abs(tight))))
        result["Radau_relative_endpoint_error"] = float(np.linalg.norm(tight[-1]-fields[-1])/np.linalg.norm(tight[-1]))
        result["Radau_readout_disagreements"] = int(sum(
            (np.isnan(a["confirmation_time"]) != np.isnan(b["confirmation_time"])) or a["winner"] != b["winner"] or
            a["later_loss"] != b["later_loss"] or a["final_winner"] != b["final_winner"] or a["final_candidates"] != b["final_candidates"]
            for a, b in zip(rows, rr)))
        result["Radau_confirmation_time_error"] = max((abs(a["confirmation_time"]-b["confirmation_time"]) for a,b in zip(rows,rr)
            if np.isfinite(a["confirmation_time"]) and np.isfinite(b["confirmation_time"])), default=0.)
        arrays.update(Radau_final=tight[-1], Radau_times=600+tt, **{"Radau_"+k: v for k, v in sig2.items()})
    np.savez_compressed(target, **arrays)
    mp.write_text(json.dumps(dict(kernel_sha256=kernel, source_sha256=sha(src), npz_sha256=sha(target), summary=result, readouts=rows), indent=2)+"\n", encoding="utf-8")
    main = next(r for r in rows if r["observation"] == "NICD" and r["high"] == .8 and r["dwell"] == 10.)
    print("long", name(s), "T", main["confirmation_time"], "candidates", main["final_candidates"], "drift", result["endpoint_scaled_rhs"], flush=True)
    return result, rows


def fast_case(point, tau, kernel, reuse=False):
    path = OUT/"fast_refinement"/f"{point}_tau{tau}.npz"; mp = path.with_suffix(".json")
    if reuse and path.exists() and mp.exists():
        meta = json.loads(mp.read_text())
        if (meta["kernel_sha256"] != kernel or meta["npz_sha256"] != sha(path) or
                meta["source_sha256"] != sha(ROOT/meta["reference_path"])): raise RuntimeError("changed fast case")
        return meta["summary"]
    s = dict(point=point, seed=SEEDS[0], bias=.5, model="AES", tau_E=tau, tau_S=10.)
    p = parameters(point); ids, m, _ = patch(7, .5); initial, _ = starting_fields(s, p, m)
    fields, times, _ = integrate(initial, p, adjacency((SIDE, SIDE)), m, "AES", tau)
    signals = measured(fields, p, m, "AES", ids)
    src = OUT/"cases"/f"primary_{point}_0.5_{SEEDS[0]}_AS_0.0_10.0.npz"; base = np.load(src)
    error = float(max(np.max(abs(signals[k]-base["cluster_"+k])/
                             np.maximum(1., abs(base["cluster_"+k]))) for k in ("D", "A", "S")))
    result = dict(point=point, tau_E=tau, max_recorded_DAS_scaled_error=error,
        relative_endpoint_error=float(np.linalg.norm(fields[-1][[0,1,2,4]]-base["final"])/np.linalg.norm(base["final"])))
    rows = readouts(times, signals, p)
    np.savez_compressed(path, initial=initial, final=fields[-1], times=times, **{"cluster_"+k: v for k, v in signals.items()})
    mp.write_text(json.dumps(dict(kernel_sha256=kernel, reference_path=src.relative_to(ROOT).as_posix(), source_sha256=sha(src), npz_sha256=sha(path), summary=result, readouts=rows), indent=2)+"\n", encoding="utf-8")
    print("fast", result, flush=True); return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--reuse", action="store_true"); parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(); freeze(); kernel = followup_kernel()
    for folder in ("long_horizon", "fast_refinement"): (OUT/folder).mkdir(exist_ok=True)
    runs = pd.read_csv(OUT/"runs.csv"); selected = set(runs.loc[runs.endpoint_scaled_rhs >= 1e-7, "name"])
    selected_specs = [s for s in specs() if name(s) in selected]
    if len(selected_specs) != 80: raise RuntimeError("long-horizon selection changed")
    selected_inputs = dict(source_sha256=sha(OUT/"runs.csv"), cases=sorted(selected), kernel_sha256=kernel)
    frozen_input = OUT/"long_horizon_inputs.json"
    if frozen_input.exists():
        previous = json.loads(frozen_input.read_text())
        if previous["cases"] != selected_inputs["cases"] or previous["kernel_sha256"] != kernel:
            raise RuntimeError("changed scientific long-horizon inputs")
        # runs.csv includes elapsed execution times. A fresh reproduction may
        # change its bytes without changing the frozen identities. Raw source
        # NPZ checksums are independently verified for every reused continuation.
        if previous["source_sha256"] != selected_inputs["source_sha256"]:
            history = OUT/"long_horizon_input_history.json"
            records = json.loads(history.read_text()) if history.exists() else []
            records.append(dict(previous=previous, current=selected_inputs,
                reason="refresh run-specific CSV checksum; scientific identities and kernel unchanged"))
            history.write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")
    frozen_input.write_text(json.dumps(selected_inputs, indent=2)+"\n", encoding="utf-8")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = list(pool.map(partial(continuation, kernel=kernel, reuse=args.reuse), selected_specs))
    long_runs = pd.DataFrame([s for s, _ in result]); long_runs.to_csv(OUT/"long_horizon_runs.csv", index=False)
    long_read = pd.DataFrame([dict(**s, **r) for s, rows in result for r in rows]); long_read.to_csv(OUT/"long_horizon_readouts.csv", index=False)
    fast = [fast_case(point, tau, kernel, args.reuse) for point in ("P2", "P3") for tau in (.001, .0001)]
    pd.DataFrame(fast).to_csv(OUT/"fast_refinement_checks.csv", index=False)
    primary = long_read[(long_read.high == .8)&(long_read.dwell == 10.)&(long_read.observation == "NICD")]
    original = pd.read_csv(OUT/"readouts.csv"); original = original[(original.high == .8)&(original.dwell == 10.)&(original.observation == "NICD")].set_index("name")
    changed = sum(int(r.final_candidates != original.loc[r.name, "final_candidates"]) for r in primary.itertuples())
    stationary = long_runs.endpoint_scaled_rhs < 1e-7
    summary = dict(kernel_sha256=kernel, continued_cases=len(long_runs), independent_Radau_cases=int(long_runs.Radau_scaled_trajectory_error.notna().sum()),
        original_horizon=600., extended_horizon=2400., stationary_endpoints=int(stationary.sum()),
        max_final_scaled_rhs=float(long_runs.endpoint_scaled_rhs.max()), max_stationary_leading_real=float(long_runs.loc[stationary, "endpoint_leading_real"].max()),
        primary_endpoint_count_changes=changed, max_Radau_scaled_trajectory_error=float(long_runs.Radau_scaled_trajectory_error.max()),
        Radau_readout_disagreements=int(long_runs.Radau_readout_disagreements.sum()), max_Radau_confirmation_difference=float(long_runs.Radau_confirmation_time_error.max()),
        fast_refinement_cases=4, new_integrations=88)
    (OUT/"followup_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8"); print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__": main()
