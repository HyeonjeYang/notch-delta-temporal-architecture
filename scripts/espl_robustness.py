"""Frozen E(spl) robustness: parameter, initial-state and induction-law controls.

Run --protocol-only before computation. All outcomes, failures and extensions are
retained. Existing E(spl)/cluster study files and scientific kernels are unchanged.
"""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[key] = "1"
import argparse
import dataclasses
import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import qmc
from model.params import P0, NotchDeltaParams
from model.fixed_point import homogeneous_fixed_point
from model.jacobian import jacobian_block
from scripts.cluster_selection import patch, SIDE, BACKGROUND
from scripts.espl_comparison import readouts
from scripts.espl_models import mode_block, loop
from scripts.espl_robustness_models import (initial_state, unpack, rhs, integrate)
from scripts.robustness_study import parameters as broad_parameters
from scripts.reviewer_models import adjacency
from scripts.reviewer_protocol import sha
from stability.mode_scan import UNIQUE_MU
from stability.sensitivity import PARAM_NAMES

OUT = ROOT / "figures/data/espl_robustness"
SEEDS = tuple(range(2026102401, 2026102405))
CONFIGS = (("AS", 0.), ("AE", 1.), ("AES", 1.), ("AES", 4.), ("DNA", 0.))


def protocol():
    return dict(version=2, history="Preflight arithmetic correction: initial-E64, total1360; all case combinations unchanged. Linear grid/check details fixed before any robustness results.", study_date="2026-10-18", timing="design frozen before new robustness results",
        scope="Conditional molecular selection, not tissue-calibrated E(spl) or a biological probability measure",
        linear=dict(n=2048, seed=2026101806, bounds="original [0.1,10] x P0 for rates/constants; Hill uniform1..6", modes=54,
                    models="AS,AE tauE=tauS,DNA,AES tauE/tauS0.1/1/4", classification="strict Re>0; also report1e-8 tolerance",
                    checks="AS/AE similarity and growth; all spectra deposited; Nyquist at anchors/sample1730 and up to3 largest absolute changed-growth margins per AES ratio and direction, mu-3/6, all6 configurations,4000/8000 frequency grids",
                    iso_gain="reference sample1730,61 logarithmic tauS0.1..1000 x61 tauE0.01..1000; compensated lamS,dS; AES all54 modes; same equilibrium and DC gain throughout"),
        neighborhood=dict(points=["P2", "P3"], vectors_per_point=24, lhs_seeds=[2026101807,2026101808],
                          bounds="all13 parameters independently log-uniform0.8..1.25 times their anchor, including Hill exponents",
                          initial_seeds=list(SEEDS[:2]), biases=[.5,2.], models=[list(c) for c in CONFIGS], runs=960),
        references=dict(points=["P2","P3"], seeds=list(SEEDS), biases=[.5,2.], models=[list(c) for c in CONFIGS], runs=80),
        geometry=dict(points=["P2","P3"], sizes=[5,6], seeds=list(SEEDS), biases=[.5,2.], models=[list(c) for c in CONFIGS[:4]], runs=128),
        initial_E=dict(points=["P2","P3"], seeds=list(SEEDS), biases=[.5,2.], models=["AES tauE/tauS1/4"],
                       E0="E0=factor*A0, factor0.25/4; physical D,N,A,S initial fields unchanged", runs=64),
        induction=dict(points=["P2","P3"], seeds=list(SEEDS), biases=[.5,2.], models=["AE tauE=tauS","AES tauE=tauS"],
                       H="Hill(A;K_E,r), r1/2, K_E/A_homogeneous*=0.5/2; feedback q(H^-1(E)); all static curves and local poles preserved",
                       qualification="inverse repression is a constructed matched control, not measured gene-specific induction", runs=128),
        total_production_cases=1360, initial="low-competence equilibrium times centred/max-normalised PCG64 uniform relative1e-4 D,N,A; S=q(A); E=H(A) except initial_E controls",
        graph="9x9 periodic; all cells retain six contacts; competence0.02 outside fixed5/6/7 patch and1 inside, centre1+b",
        solver=dict(method="BDF sparse analytic Jacobian", rtol=1e-9, atol=1e-12, max_step=.5, record=.5, primary_horizon=600.,
                    extension="every endpoint scaled drift>=1e-7 continues from stored state to2400, independent of outcome; retain primary600 readouts",
                    failure="retain exception and failed count; no clipping or unreported solver substitution"),
        numerical=dict(cases=24, repeats="each tight BDF and independent Radau,1e-11/1e-14,cap0.25 through the same final horizon",
                       selection="first seed,bias0.5: each anchor AS/AE/AES4 (6), each first neighborhood vector AS/AE/AES4 (6), Hill K0.5 r1/2 AE/AES1 at both anchors (8), both initialE factors AES4 at both anchors (4)",
                       comparisons="all cells/species/records; both observation maps, all9 q/dwell combinations; primary and final horizons"),
        readout="unchanged q0.7/0.8/0.9,dwell5/10/20; primary0.8/10; hS(A) primary, hS(H^-1(E)) secondary; no assigned time for censoring; later loss retained",
        inference="parameter vectors, not paired starts, are uncertainty units; report conditional counts and paired differences without biological-prevalence or universal-robustness claims",
        policy="retain zero/multiple candidates, changed outcomes, failures, all nonstationary extensions; no tuning after results")


def kernel_hash():
    paths = [Path(__file__).resolve(), ROOT/"scripts/espl_robustness_models.py", ROOT/"scripts/espl_models.py",
             ROOT/"scripts/espl_comparison.py", ROOT/"scripts/cluster_selection.py", ROOT/"scripts/reviewer_models.py",
             ROOT/"scripts/robustness_study.py"]
    for folder in ("model","control","geometry","stability"): paths.extend((ROOT/folder).glob("*.py"))
    source = "".join(p.relative_to(ROOT).as_posix()+"\0"+p.read_text(encoding="utf-8")+"\0" for p in sorted(set(paths)))
    return hashlib.sha256(source.encode()).hexdigest()


def base(point): return dataclasses.replace(P0, lam_N=2. if point=="P2" else 5.623)


def specifications():
    def item(group, point, pid, p, bias, seed, model, ratio, **extra):
        return dict(group=group, point=point, parameter_id=pid, params=dataclasses.asdict(p), bias=bias, seed=seed,
                    model=model, E_ratio=ratio, n=extra.get("n",7), induction=extra.get("induction","linear"),
                    induction_n=extra.get("induction_n",1.), K_ratio=extra.get("K_ratio",1.), E_factor=extra.get("E_factor",1.))
    for point, lhs_seed in (("P2",2026101807),("P3",2026101808)):
        p0=base(point); u=qmc.LatinHypercube(13,seed=lhs_seed).random(24)
        for j, row in enumerate(u):
            factors=np.exp(np.log(.8)+row*np.log(1.25/.8))
            p=dataclasses.replace(p0,**{k:float(getattr(p0,k)*v) for k,v in zip(PARAM_NAMES,factors)})
            for bias in (.5,2.):
                for seed in SEEDS[:2]:
                    for model,ratio in CONFIGS: yield item("neighborhood",point,f"{point}_{j:02d}",p,bias,seed,model,ratio)
        for bias in (.5,2.):
            for seed in SEEDS:
                for model,ratio in CONFIGS: yield item("reference",point,point+"_base",p0,bias,seed,model,ratio)
                for n in (5,6):
                    for model,ratio in CONFIGS[:4]: yield item("geometry",point,point+"_base",p0,bias,seed,model,ratio,n=n)
                for factor in (.25,4.):
                    for ratio in (1.,4.): yield item("initial_E",point,point+"_base",p0,bias,seed,"AES",ratio,E_factor=factor)
                for exponent in (1.,2.):
                    for K_ratio in (.5,2.):
                        for model in ("AE","AES"): yield item("induction",point,point+"_base",p0,bias,seed,model,1.,induction="hill",induction_n=exponent,K_ratio=K_ratio)


def name(s):
    encoded=json.dumps(s,sort_keys=True,separators=(",",":")).encode()
    return s["group"]+"_"+s["point"]+"_"+hashlib.sha256(encoded).hexdigest()[:16]


def selected(s):
    if s["seed"]!=SEEDS[0] or s["bias"]!=.5: return False
    config=(s["model"],s["E_ratio"])
    if s["group"]=="reference": return config in (("AS",0.),("AE",1.),("AES",4.))
    if s["group"]=="neighborhood": return s["parameter_id"].endswith("_00") and config in (("AS",0.),("AE",1.),("AES",4.))
    if s["group"]=="induction": return s["K_ratio"]==.5
    if s["group"]=="initial_E": return s["E_ratio"]==4.
    return False


def freeze():
    OUT.mkdir(parents=True,exist_ok=True); value=protocol(); path=OUT/"protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=value: raise RuntimeError("frozen robustness protocol changed")
    if not path.exists(): path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    specs=list(specifications()); assert len(specs)==1360 and len({name(s) for s in specs})==1360
    assert sum(map(selected,specs))==24
    design=OUT/"designs.json"
    if design.exists() and json.loads(design.read_text(encoding="utf-8"))!=specs: raise RuntimeError("frozen case inputs changed")
    if not design.exists(): design.write_text(json.dumps(specs,indent=2)+"\n",encoding="utf-8")
    return specs


def settings(s):
    p=NotchDeltaParams(**s["params"]); ids,m,_=patch(s["n"],s["bias"]); W=adjacency((SIDE,SIDE))
    fp=homogeneous_fixed_point(p); K=s["K_ratio"]*fp[2]; tau=s["E_ratio"]/p.d_ASC
    args=(p,W,m,s["model"],tau,s["induction"],K,s["induction_n"])
    return p,ids,m,W,K,tau,args


def signals(fields,p,m,model,kind,K,exponent,ids):
    f=fields.transpose(1,0,2).reshape(fields.shape[1],-1)
    mm=np.broadcast_to(m,(len(fields),len(m))).ravel()
    values=unpack(f,p,mm,model,kind,K,exponent)
    return {k:v.reshape(len(fields),-1)[:,ids] for k,v in zip(("D","N","A","E","S","U"),values)}


def observation_rows(times, obs, p):
    # E on the old readout API means equivalent repressive input, not raw Hill E.
    return readouts(times,dict(obs,E=obs["U"]),p)


def drift(final,args): return float(np.max(abs(rhs(0,final.ravel(),*args).reshape(final.shape))/np.maximum(1.,abs(final))))


def run(s,kernel,reuse=False):
    path=OUT/"cases"/(name(s)+".npz"); mp=path.with_suffix(".json")
    if reuse and mp.exists():
        meta=json.loads(mp.read_text(encoding="utf-8"))
        if meta["kernel_sha256"]!=kernel: raise RuntimeError("changed robustness kernel")
        if meta["summary"]["status"]=="complete":
            if sha(path)!=meta["npz_sha256"]: raise RuntimeError("changed raw robustness case")
            return meta["summary"],meta["readouts"]
    start=time.perf_counter(); info={k:v for k,v in s.items() if k!="params"}; info.update(name=name(s))
    try:
        p,ids,m,W,K,tau,args=settings(s)
        bg=homogeneous_fixed_point(dataclasses.replace(p,lam_ASC=p.lam_ASC*BACKGROUND))
        xi=np.random.Generator(np.random.PCG64(s["seed"])).uniform(-1,1,(3,SIDE*SIDE))
        xi-=xi.mean(axis=1,keepdims=True);xi/=abs(xi).max(axis=1,keepdims=True)
        initial=initial_state(bg[:3,None]*(1+1e-4*xi),p,m,s["model"],s["induction"],K,s["induction_n"],s["E_factor"])
        fields,times,stats=integrate(initial,*args); final600=fields[-1].copy(); d600=drift(final600,args)
        obs=signals(fields,p,m,s["model"],s["induction"],K,s["induction_n"],ids)
        rows=[dict(horizon=600.,**r) for r in observation_rows(times,obs,p)]
        extended=d600>=1e-7
        if extended:
            f2,t2,_=integrate(final600,*args,start=600.,end=2400.)
            fields=np.concatenate([fields,f2[1:]]);times=np.r_[times,t2[1:]]
            obs=signals(fields,p,m,s["model"],s["induction"],K,s["induction_n"],ids)
            rows.extend(dict(horizon=2400.,**r) for r in observation_rows(times,obs,p))
        extra={"fields":fields} if selected(s) else {}
        np.savez_compressed(path,initial=initial,final600=final600,final=fields[-1],times=times,
                            **{"cluster_"+k:v for k,v in obs.items()},**extra)
        info.update(status="complete",extended=bool(extended),final_horizon=float(times[-1]),drift600=d600,
                    final_scaled_rhs=drift(fields[-1],args),minimum_accepted_field=float(fields.min()),elapsed_seconds=time.perf_counter()-start,**stats)
        meta=dict(kernel_sha256=kernel,npz_sha256=sha(path),summary=info,readouts=rows)
    except Exception as exc:
        info.update(status="failed",error=repr(exc),elapsed_seconds=time.perf_counter()-start)
        rows=[];meta=dict(kernel_sha256=kernel,summary=info,readouts=rows,traceback=traceback.format_exc())
    mp.write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    return info,rows


def numerical(s,kernel,reuse=False):
    path=OUT/"controls"/(name(s)+".npz");mp=path.with_suffix(".json");src=OUT/"cases"/(name(s)+".npz")
    if reuse and mp.exists():
        old=json.loads(mp.read_text(encoding="utf-8"))
        if old["kernel_sha256"]!=kernel or old["source_sha256"]!=sha(src) or old["npz_sha256"]!=sha(path): raise RuntimeError("stale robustness control")
        return old["summary"]
    p,ids,m,W,K,tau,args=settings(s);z=np.load(src);base=z["fields"];times=z["times"]
    row=dict(name=name(s),group=s["group"],point=s["point"],model=s["model"],E_ratio=s["E_ratio"]);stored={}
    base_obs=signals(base,p,m,s["model"],s["induction"],K,s["induction_n"],ids)
    for method in ("BDF","Radau"):
        f,t,_=integrate(z["initial"],*args,end=float(times[-1]),tight=True,method=method)
        error=float(np.max(abs(f-base)/np.maximum(1.,abs(f)))); obs=signals(f,p,m,s["model"],s["induction"],K,s["induction_n"],ids)
        differences=0;max_time=0.;comparisons=0
        for horizon in sorted(set((600.,float(t[-1])))):
            mask=t<=horizon
            aa=observation_rows(t[mask],{k:v[mask] for k,v in base_obs.items()},p)
            bb=observation_rows(t[mask],{k:v[mask] for k,v in obs.items()},p)
            for a,b in zip(aa,bb):
                comparisons+=1
                differences+=int(any(a[k]!=b[k] for k in ("winner","later_loss","final_single","final_candidates","final_suppressed")) or np.isfinite(a["confirmation_time"])!=np.isfinite(b["confirmation_time"]))
                if np.isfinite(a["confirmation_time"]) and np.isfinite(b["confirmation_time"]): max_time=max(max_time,abs(a["confirmation_time"]-b["confirmation_time"]))
        row.update({method+"_scaled_trajectory_error":error,method+"_readout_disagreements":differences,
                    method+"_readout_comparisons":comparisons,method+"_confirmation_time_difference":max_time})
        stored[method+"_fields"]=f
    np.savez_compressed(path,times=times,**stored)
    mp.write_text(json.dumps(dict(kernel_sha256=kernel,source_sha256=sha(src),npz_sha256=sha(path),summary=row),indent=2)+"\n",encoding="utf-8")
    return row


def linear_study():
    values=broad_parameters(2026101806,2048);pd.DataFrame(values,columns=PARAM_NAMES).to_csv(OUT/"linear_parameters.csv",index_label="sample_id")
    records=[];all_poles=[];max_sim=0.;max_rate_diff=0.
    configs=(("AS",0.),("AE",1.),("AES",.1),("AES",1.),("AES",4.),("DNA",0.))
    for j,vec in enumerate(values):
        p=NotchDeltaParams(**dict(zip(PARAM_NAMES,map(float,vec))));fp=homogeneous_fixed_point(p)
        old=np.stack([jacobian_block(mu,fp,p) for mu in UNIQUE_MU]);as_ev=np.linalg.eigvals(old)
        gain=float(loop(0.,-3.,fp,p,"AS").real)
        for model,ratio in configs:
            tau=ratio/p.d_ASC
            J=old if model=="AS" else np.stack([mode_block(mu,fp,p,model,tau) for mu in UNIQUE_MU])
            ev=as_ev if model=="AS" else np.linalg.eigvals(J);lead=ev.real.max(axis=1);i=int(np.argmax(lead[:-1]))
            if model=="AE":
                qp=old[0,3,2]/p.d_ASC;scale=np.array([1.,1.,1.,1/qp])
                max_sim=max(max_sim,float(np.max(abs(J-scale[None,:,None]*old/scale[None,None,:]))/max(1.,abs(J).max())))
                max_rate_diff=max(max_rate_diff,float(np.max(abs(lead-as_ev.real.max(axis=1)))))
            records.append(dict(sample_id=j,model=model,E_ratio=ratio,gain=gain,leading_nonuniform=float(lead[i]),dominant_mu=float(UNIQUE_MU[i]),
                                leading_uniform=float(lead[-1]),K_leading=float(lead[0]),K_rhp=int(sum(ev[0].real>0)),unstable=bool(lead[i]>0),unstable_tol1e8=bool(lead[i]>1e-8)))
            all_poles.append((j,model,ratio,ev))
        if (j+1)%256==0: print(f"linear {j+1}/2048",flush=True)
    table=pd.DataFrame(records);table.to_csv(OUT/"linear_results.csv",index=False)
    for model,ratio in configs:
        arr=np.stack([ev for _,mo,ra,ev in all_poles if mo==model and ra==ratio])
        np.savez_compressed(OUT/f"linear_poles_{model}_{ratio}.npz",poles=arr,mu=UNIQUE_MU)
    pd.DataFrame([dict(sample_id=i,**dict(zip(PARAM_NAMES,vec))) for i,vec in enumerate(values)]).to_csv(OUT/"linear_parameter_inputs.csv",index=False)
    (OUT/"linear_summary.json").write_text(json.dumps(dict(samples=2048,max_AS_AE_similarity_relative_error=max_sim,
        max_AS_AE_leading_rate_difference=max_rate_diff),indent=2)+"\n",encoding="utf-8")
    as_table=table[table.model=="AS"].set_index("sample_id");chosen=set()
    for ratio in (.1,1.,4.):
        sub=table[(table.model=="AES")&(table.E_ratio==ratio)].set_index("sample_id")
        for direction in ("stabilised","destabilised"):
            mask=(as_table.unstable&~sub.unstable) if direction=="stabilised" else (~as_table.unstable&sub.unstable)
            eligible=sub[mask].copy();eligible["margin"]=abs(eligible.leading_nonuniform)
            chosen.update(eligible.sort_values(["margin","sample_id"],ascending=[False,True]).head(3).index)
    cases=[(f"lhs_{i}",NotchDeltaParams(**dict(zip(PARAM_NAMES,map(float,values[i]))))) for i in sorted(chosen)]
    ref=pd.read_csv(ROOT/"figures/data/global_sample_parameters.csv")
    p1730=NotchDeltaParams(**{k:float(ref.iloc[1730][k]) for k in PARAM_NAMES})
    cases.extend([("P0",P0),("P2",base("P2")),("P3",base("P3")),("sample1730",p1730)])
    checks=[]
    for label,p in cases:
        fp=homogeneous_fixed_point(p)
        for model,ratio in configs:
            tau=ratio/p.d_ASC
            for mu in (-3.,6.):
                ev=np.linalg.eigvals(mode_block(mu,fp,p,model,tau));expected=int(sum(ev.real>0));counts=[];phase=[]
                for grid in (4000,8000):
                    wp=max(1.,float(abs(ev).max()))*np.logspace(-9,5,grid);w=np.r_[-wp[::-1],0.,wp]
                    f=1-loop(1j*w,mu,fp,p,model,tau);angle=np.unwrap(np.angle(f))
                    counts.append(int(round(-(angle[-1]-angle[0])/(2*np.pi))));phase.append(float(abs(np.angle(f[1:]/f[:-1])).max()))
                checks.append(dict(case=label,model=model,E_ratio=ratio,mu=mu,n_rhp=expected,winding4000=counts[0],winding8000=counts[1],
                                   resolved=bool(counts==[expected,expected] and max(phase)<.2),max_phase_increment=max(phase)))
    pd.DataFrame(checks).to_csv(OUT/"nyquist_checks.csv",index=False)
    fp=homogeneous_fixed_point(p1730);grid=[]
    for ts in np.geomspace(.1,1000,61):
        p=dataclasses.replace(p1730,d_ASC=1/ts,lam_ASC=p1730.lam_ASC/(p1730.d_ASC*ts))
        old=np.stack([jacobian_block(mu,fp,p) for mu in UNIQUE_MU]);J=np.zeros((len(UNIQUE_MU),5,5));J[:,:3,:3]=old[:,:3,:3]
        J[:,0,4]=old[:,0,3];J[:,4,3]=old[:,3,2];J[:,4,4]=-p.d_ASC
        for te in np.geomspace(.01,1000,61):
            J[:,3,2]=1/te;J[:,3,3]=-1/te;ev=np.linalg.eigvals(J);lead=ev.real.max(axis=1)
            grid.append(dict(tau_S=ts,tau_E=te,gain=float(loop(0.,-3.,fp,p,"AES",te).real),
                             leading_nonuniform=float(lead[:-1].max()),leading_uniform=float(lead[-1]),K_rhp=int(sum(ev[0].real>0)),max_mode_rhp=int((ev.real>0).sum(axis=1).max())))
    pd.DataFrame(grid).to_csv(OUT/"iso_gain_grid.csv",index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--protocol-only",action="store_true")
    parser.add_argument("--reuse",action="store_true");parser.add_argument("--workers",type=int,default=4);parser.add_argument("--skip-linear",action="store_true")
    args=parser.parse_args();specs=freeze()
    if args.protocol_only: print("Frozen1360 production cases,24 independent control cases and2048 linear parameter inputs");return
    for folder in ("cases","controls"): (OUT/folder).mkdir(exist_ok=True)
    kernel=kernel_hash();(OUT/"kernel_sha256.txt").write_text(kernel+"\n",encoding="ascii")
    if not args.skip_linear: linear_study()
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(partial(run,kernel=kernel,reuse=args.reuse),specs)):
            results.append(result)
            if (i+1)%64==0: print(f"trajectories {i+1}/1360",flush=True)
    runs=pd.DataFrame([r for r,_ in results]);runs.to_csv(OUT/"runs.csv",index=False)
    reads=pd.DataFrame([dict(**r,**q) for r,rr in results for q in rr]);reads.to_csv(OUT/"readouts.csv",index=False)
    controls=[s for s in specs if selected(s) and (OUT/"cases"/(name(s)+".npz")).exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool: checks=list(pool.map(partial(numerical,kernel=kernel,reuse=args.reuse),controls))
    pd.DataFrame(checks).to_csv(OUT/"controls.csv",index=False)
    unique={s["parameter_id"]:s["params"] for s in specs}
    pd.DataFrame([dict(parameter_id=k,**v) for k,v in unique.items()]).to_csv(OUT/"nonlinear_parameters.csv",index=False)
    summary=dict(kernel_sha256=kernel,production_cases=len(runs),failures=int((runs.status!="complete").sum()),
                 numerical_cases=len(checks),protocol_sha256=sha(OUT/"protocol.json"),designs_sha256=sha(OUT/"designs.json"))
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
    if kernel_hash()!=kernel: raise RuntimeError("robustness scientific sources changed during run")
    if summary["failures"]: raise RuntimeError("Retained failed cases require inspection; no complete-study claim")


if __name__=="__main__":main()
