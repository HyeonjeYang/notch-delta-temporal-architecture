"""Finite competent patches: molecular selection, timing and feedback dependence.

This is a conditional model experiment, not a neuroblast fate classifier.
The main model and historical numerical kernels are unchanged.
"""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
import argparse,dataclasses,hashlib,json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.sparse import diags,bmat
from model.params import P0
from model.equations import hill_D,hill_ASC,dhillD_dS,dhillS_dA
from model.fixed_point import homogeneous_fixed_point
from geometry.lattice import NEIGHBOR_OFFSETS
from scripts.reviewer_models import adjacency,lattice_jacobian
from scripts.reviewer_protocol import sha
OUT=ROOT/"figures/data/cluster_selection"
SEEDS=tuple(range(2026102301,2026102309))
SIDE=9;END=600.;RECORD=.5;BACKGROUND=.02


def protocol():
    return dict(version=5,history="v1-to2: preflight count arithmetic224. v2-to3: direct production-minus-loss avoids cancellation/BDF slowdown. v3-to4: evaluate blocked A0 exp(-dA t) exactly, preventing negative roundoff below atol. v4-to5: record known initial state exactly, avoiding t=0 BDF dense-interpolation cancellation on restoration. Earlier cases/source/protocols and raw diagnostics retained; all224 recomputed. Biological equations, conditions, initial fields, readouts and tolerances unchanged",
        scope="Operational molecular selection in a prescribed competent patch; no calibrated fate/commitment or delamination variable",
        lattice=[SIDE,SIDE],background_competence=BACKGROUND,
        cluster="centre plus first n-1 fixed NEIGHBOR_OFFSETS (n=5/6/7); complete periodic six-neighbour graph retained, no cut edges",
        spatial_bias="centre proneural production multiplier 1+b; other competent cells multiplier1; b=0,0.5,2 for primary, b=0,2 for controls; imposed cue, not data fitted",
        primary=dict(points={"P2":2.,"P3":5.623},sizes=[7],biases=[0.,.5,2.],seeds=list(SEEDS),models=["full","DNA"],runs=96),
        geometry=dict(sizes=[5,6],points=["P2","P3"],biases=[0.,2.],seeds=list(SEEDS[:4]),models=["full","DNA"],runs=64),
        turnover=dict(size=7,points=["P2","P3"],biases=[0.,2.],seeds=list(SEEDS[:4]),alpha=[.25,4.],model="full",runs=32),
        block=dict(size=7,points=["P2","P3"],biases=[0.,2.],seeds=list(SEEDS[:4]),models=["full","DNA"],runs=32,
            intervention="NICD transduction efficacy eta=0, retaining ligand/receptor binding depletion; not fN deletion"),
        initial="homogeneous low-competence background D,N,A times centred/max-normalised 1e-4 U[-1,1] fields; S=m*Sq(A) in full and reconstruction in DNA; same fields across pairs and alpha; PCG64(seed)",
        solver=dict(method="BDF analytic sparse Jacobian; blocked NICD decay evaluated exactly, other channels integrated",rtol=1e-9,atol=1e-12,max_step=.5,record=.5,horizon=END),
        readout=dict(high=[.7,.8,.9],dwell=[5.,10.,20.],primary_high=.8,primary_dwell=10.,
            candidate="hD(S)>=high AND hS(A)>=high",suppressed="hD(S)<=1-high AND hS(A)<=1-high",
            selection="exactly one candidate and every other competent cell suppressed, same identity throughout dwell; report confirmation time, not retrospective onset",
            censor="no confirmed selection before horizon is censored, not set to horizon; record later loss and final plateau separately",
            deadlines=[25.,50.,100.,200.,400.,600.]),
        withdrawal="all 48 primary full endpoints, eta=0 for100 then eta=1 for200, same stored fields; fixed intervention times even if no single candidate; one observed loss is signalling-dependence, not an experimental fate reversal",
        checks="first-seed primary cases: tighter BDF and independent Radau; dense complete final spectra and feedback Schur identity at every primary full endpoint meeting drift criterion; no DC eigenvalue treated as complete stability test",
        policy="retain failures/multiple/zero candidates, all threshold/dwell results and imposed bias; no fitting thresholds to force one winner, no additional commitment switch")


def freeze():
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/"protocol.json";value=protocol()
    if p.exists() and json.loads(p.read_text())!=value:raise RuntimeError("frozen cluster protocol changed")
    if not p.exists():p.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def kernel_hash():
    paths=[Path(__file__).resolve(),ROOT/"scripts/reviewer_models.py"]
    for folder in ("model","geometry"):paths.extend((ROOT/folder).glob("*.py"))
    text="".join(p.relative_to(ROOT).as_posix()+"\0"+p.read_text(encoding="utf-8")+"\0" for p in sorted(set(paths)))
    return hashlib.sha256(text.encode()).hexdigest()


def patch(n,bias):
    if n not in (5,6,7):raise ValueError(n)
    centre=(SIDE//2,SIDE//2)
    coords=[centre]+[(centre[0]+dr,centre[1]+dc) for dr,dc in NEIGHBOR_OFFSETS[:n-1]]
    ids=np.array([r*SIDE+c for r,c in coords]);m=np.full(SIDE*SIDE,BACKGROUND);m[ids]=1.;m[ids[0]]=1+bias
    return ids,m,np.array(coords)


def rhs(t,y,p,W,m,model,eta=1.):
    ns=4 if model=="full" else 3
    D,N,A,*extra=y.reshape(ns,-1);sD=W@D;sN=W@N
    S=extra[0] if model=="full" else m*p.lam_ASC/p.d_ASC*hill_ASC(A,p)
    # Compute the regional production directly. Adding a correction to the
    # unmasked production loses accuracy when it nearly cancels that term.
    f=[p.lam_D*hill_D(S,p)-D*(p.d_D+p.f_D*sN+p.k_cis*N),
       p.lam_N-N*(p.d_N+p.f_N*sD+p.k_cis*D),eta*p.f_N*N*sD-p.d_A*A]
    if model=="full":f.append(p.lam_ASC*m*hill_ASC(A,p)-p.d_ASC*S)
    return np.array(f).ravel()


def jacobian(y,p,W,m,model,eta=1.):
    ns=4 if model=="full" else 3;cells=W.shape[0];D,N,A,*rest=y.reshape(ns,-1)
    base=lattice_jacobian(y,p,W,model);blocks=[[base[i*cells:(i+1)*cells,j*cells:(j+1)*cells] for j in range(ns)] for i in range(ns)]
    blocks[2][0]=eta*blocks[2][0];blocks[2][1]=eta*blocks[2][1]
    if model=="full":blocks[3][2]=diags(p.lam_ASC*m*np.array([dhillS_dA(a,p) for a in A]))
    else:
        Sq=m*p.lam_ASC/p.d_ASC*hill_ASC(A,p)
        derivative=np.array([dhillD_dS(s,p) for s in Sq])*m*p.lam_ASC/p.d_ASC*np.array([dhillS_dA(a,p) for a in A])
        blocks[0][2]=diags(p.lam_D*derivative)
    return bmat(blocks,format="csc")


def molecular_states(S,A,p,high=.8):
    active=hill_D(S,p);uninhibited=hill_ASC(A,p)
    candidates=(active>=high)&(uninhibited>=high)
    suppressed=(active<=1-high)&(uninhibited<=1-high)
    good=(candidates.sum(axis=-1)==1)&((candidates|suppressed).all(axis=-1))
    identity=np.where(good,candidates.argmax(axis=-1),-1)
    return identity,candidates.sum(axis=-1),suppressed.sum(axis=-1)


def confirmation(times,identity,dwell):
    """Recorded-grid persistence; confirmation occurs after the whole dwell has elapsed."""
    times=np.asarray(times);identity=np.asarray(identity)
    start=0
    for end in range(len(times)):
        if identity[end]<0 or (end and identity[end]!=identity[end-1]):start=end
        if identity[end]>=0 and times[end]-times[start]>=dwell-1e-12:
            return float(times[end]),int(identity[end]),bool(np.any(identity[end:]!=identity[end]))
    return np.nan,-1,False


def readouts(times,fields,ids,m,p,model):
    A=fields[:,2,ids]
    S=fields[:,3,ids] if model=="full" else m[ids]*p.lam_ASC/p.d_ASC*hill_ASC(A,p)
    rows=[]
    for high in (.7,.8,.9):
        identity,counts,supp=molecular_states(S,A,p,high)
        for dwell in (5.,10.,20.):
            t,who,lost=confirmation(times,identity,dwell)
            row=dict(high=high,dwell=dwell,confirmation_time=t,winner=who,later_loss=lost,
                final_single=bool(identity[-1]>=0),final_winner=int(identity[-1]),final_candidates=int(counts[-1]),final_suppressed=int(supp[-1]))
            for deadline in (25.,50.,100.,200.,400.,600.):
                # Success means an already confirmed, currently maintained molecular state.
                end=np.searchsorted(times,deadline,side="right")
                breaks=np.flatnonzero(identity[:end]!=identity[end-1])
                start=int(breaks[-1]+1) if len(breaks) else 0
                row[f"confirmed_by_{deadline:g}"]=bool(identity[end-1]>=0 and times[end-1]-times[start]>=dwell-1e-12)
            rows.append(row)
    return rows,S,A


def specifications():
    for point in ("P2","P3"):
        for bias in (0.,.5,2.):
            for seed in SEEDS:
                for model in ("full","DNA"):yield dict(group="primary",point=point,n=7,bias=bias,seed=seed,model=model,alpha=1.,eta=1.)
        for n in (5,6):
            for bias in (0.,2.):
                for seed in SEEDS[:4]:
                    for model in ("full","DNA"):yield dict(group="geometry",point=point,n=n,bias=bias,seed=seed,model=model,alpha=1.,eta=1.)
        for bias in (0.,2.):
            for seed in SEEDS[:4]:
                for alpha in (.25,4.):yield dict(group="turnover",point=point,n=7,bias=bias,seed=seed,model="full",alpha=alpha,eta=1.)
                for model in ("full","DNA"):yield dict(group="block",point=point,n=7,bias=bias,seed=seed,model=model,alpha=1.,eta=0.)


def name(spec):return "_".join(str(spec[k]) for k in ("group","point","n","bias","seed","model","alpha","eta"))


def integrate(initial,p,W,m,model,eta,end=END,tight=False,method="BDF"):
    times=np.arange(0,end+RECORD/4,RECORD)
    ns=4 if model=="full" else 3;cells=W.shape[0]
    initial=np.asarray(initial).reshape(ns,cells)
    if eta==0.:
        # This channel is exactly decoupled during blockade. Integrating its
        # exponential analytically avoids spurious negative concentrations once
        # its true value is many orders of magnitude below the absolute tolerance.
        keep=np.r_[np.arange(2*cells),np.arange(3*cells,ns*cells)]
        def reconstruct(t,y):
            state=np.empty(ns*cells);state[keep]=y;state[2*cells:3*cells]=initial[2]*np.exp(-p.d_A*t)
            return state
        fun=lambda t,y:rhs(t,reconstruct(t,y),p,W,m,model,eta)[keep]
        jac=lambda t,y:jacobian(reconstruct(t,y),p,W,m,model,eta)[keep,:][:,keep]
        y0=initial.ravel()[keep]
    else:
        fun=lambda t,y:rhs(t,y,p,W,m,model,eta)
        jac=lambda t,y:jacobian(y,p,W,m,model,eta)
        y0=initial.ravel()
    sol=solve_ivp(fun,(0,end),y0,method=method,
        jac=jac,rtol=1e-11 if tight else 1e-9,
        atol=1e-14 if tight else 1e-12,max_step=.5,t_eval=times)
    if eta==0.:fields=np.stack([reconstruct(t,y) for t,y in zip(sol.t,sol.y.T)]).reshape(len(sol.t),ns,cells)
    else:fields=sol.y.T.reshape(len(sol.t),ns,cells)
    # The initial value is supplied exactly. Dense interpolation back to t=0 can
    # cancel a tiny initial A against its much larger restoration derivative.
    fields[0]=initial
    if not sol.success or not np.all(np.isfinite(fields)) or fields.min()<=0:
        raise RuntimeError("invalid cluster trajectory: "+sol.message+f"; minimum={fields.min():.4g}")
    return fields,times


def run(spec,kernel,reuse=False):
    path=OUT/"cases"/(name(spec)+".npz");meta_path=path.with_suffix(".json")
    if reuse and path.exists() and meta_path.exists():
        meta=json.loads(meta_path.read_text())
        if meta["kernel_sha256"]!=kernel or meta["npz_sha256"]!=sha(path):raise RuntimeError("stale cluster case")
        return meta["summary"],meta["readouts"]
    start=time.perf_counter();model=spec["model"];ns=4 if model=="full" else 3
    p=dataclasses.replace(P0,lam_N=2. if spec["point"]=="P2" else 5.623,
        lam_ASC=P0.lam_ASC*spec["alpha"],d_ASC=P0.d_ASC*spec["alpha"])
    ids,m,coords=patch(spec["n"],spec["bias"]);W=adjacency((SIDE,SIDE))
    low=dataclasses.replace(p,lam_ASC=p.lam_ASC*BACKGROUND);fp=homogeneous_fixed_point(low)
    xi=np.random.Generator(np.random.PCG64(spec["seed"])).uniform(-1,1,(3,SIDE*SIDE))
    xi-=xi.mean(axis=1,keepdims=True);xi/=abs(xi).max(axis=1,keepdims=True)
    init3=fp[:3,None]*(1+1e-4*xi);S=m*p.lam_ASC/p.d_ASC*hill_ASC(init3[2],p)
    initial=np.vstack([init3,S])[:ns]
    fields,times=integrate(initial,p,W,m,model,spec["eta"])
    read,S,A=readouts(times,fields,ids,m,p,model)
    drift=float(np.max(abs(rhs(END,fields[-1].ravel(),p,W,m,model,spec["eta"])).reshape(ns,-1)/np.maximum(fp[:ns,None],1e-12)))
    s=dict(**spec,name=name(spec),final_scaled_rhs=drift,min_concentration=float(fields.min()),elapsed_seconds=time.perf_counter()-start)
    arrays=dict(times=times,cluster_S=S,cluster_A=A,cluster_D=fields[:,0,ids],initial=initial,final=fields[-1],fp=fp,competence=m,cluster_ids=ids,coords=coords)
    np.savez_compressed(path,**arrays)
    meta_path.write_text(json.dumps(dict(kernel_sha256=kernel,npz_sha256=sha(path),summary=s,readouts=read),indent=2)+"\n",encoding="utf-8")
    primary=next(r for r in read if r["high"]==.8 and r["dwell"]==10.)
    print(name(spec),"confirmed=",primary["confirmation_time"],"final candidates=",primary["final_candidates"],flush=True)
    return s,read


def controls(spec,kernel,reuse=False):
    path=OUT/"controls"/(name(spec)+".npz");meta_path=path.with_suffix(".json")
    source=OUT/"cases"/(name(spec)+".npz");source_sha=sha(source)
    if reuse and path.exists() and meta_path.exists():
        meta=json.loads(meta_path.read_text())
        if meta["kernel_sha256"]!=kernel or meta["npz_sha256"]!=sha(path) or meta["source_sha256"]!=source_sha:raise RuntimeError("stale cluster control")
        return meta["summary"]
    z=np.load(source);ids=z["cluster_ids"];m=z["competence"];p=dataclasses.replace(P0,lam_N=2. if spec["point"]=="P2" else 5.623);W=adjacency((SIDE,SIDE));model=spec["model"]
    s=dict(name=name(spec),point=spec["point"],bias=spec["bias"],seed=spec["seed"],model=model)
    arrays={}
    if model=="full":
        off,t=integrate(z["final"],p,W,m,model,0.,end=100.)
        restored,tr=integrate(off[-1],p,W,m,model,1.,end=200.)
        before=molecular_states(z["cluster_S"][-1:],z["cluster_A"][-1:],p,.8)[0][0]
        r1,S1,A1=readouts(t,off,ids,m,p,model);r2,S2,A2=readouts(tr,restored,ids,m,p,model)
        identity1,count1,_=molecular_states(S1,A1,p,.8);identity2,count2,_=molecular_states(S2,A2,p,.8)
        s.update(before_winner=int(before),off_final_candidates=int(count1[-1]),off_final_winner=int(identity1[-1]),
                 restored_final_winner=int(identity2[-1]),restored_final_candidates=int(count2[-1]),
                 restored_same_winner=bool(before>=0 and identity2[-1]==before))
        arrays.update(off_times=t,off_S=S1,off_A=A1,off_D=off[:,0,ids],restored_times=tr,restored_S=S2,restored_A=A2,restored_D=restored[:,0,ids])
        # Same heterogeneous equilibrium mapped to full and DNA. This is the linear
        # feedback partition about the endpoint, not the homogeneous mu=-3 test.
        state=z["final"].ravel();J=jacobian(state,p,W,m,"full").toarray();c=SIDE*SIDE
        plant=J[:3*c,:3*c];B=J[:3*c,3*c:];C=J[3*c:,:3*c]
        L0=C@np.linalg.solve(-plant,B)/p.d_ASC
        reduced=plant+B@C/p.d_ASC
        dna=jacobian(z["final"][:3].ravel(),p,W,m,"DNA").toarray()
        s.update(plant_leading_real=float(np.linalg.eigvals(plant).real.max()),full_leading_real=float(np.linalg.eigvals(J).real.max()),
                 DNA_at_same_state_leading_real=float(np.linalg.eigvals(dna).real.max()),
                 static_feedback_max_real=float(np.linalg.eigvals(L0).real.max()),
                 schur_relative_error=float(np.max(abs(reduced-dna))/max(1,np.max(abs(dna)))),
                 linearisation_scaled_rhs=float(np.max(abs(rhs(0,state,p,W,m,"full"))/np.repeat(z["fp"],c))))
        arrays.update(full_poles=np.linalg.eigvals(J),DNA_poles=np.linalg.eigvals(dna),static_feedback_eigenvalues=np.linalg.eigvals(L0))
    if spec["seed"]==SEEDS[0]:
        base_meta=json.loads(source.with_suffix(".json").read_text())
        base=next(r for r in base_meta["readouts"] if r["high"]==.8 and r["dwell"]==10.)
        for method in ("BDF","Radau"):
            fields,times=integrate(z["initial"],p,W,m,model,1.,tight=True,method=method)
            rr,_,_=readouts(times,fields,ids,m,p,model);target=next(r for r in rr if r["high"]==.8 and r["dwell"]==10.)
            s[method+"_tight_confirmation_time"]=target["confirmation_time"]
            s[method+"_tight_final_candidates"]=target["final_candidates"]
            s[method+"_tight_relative_endpoint_error"]=float(np.linalg.norm(fields[-1]-z["final"])/np.linalg.norm(fields[-1]))
    np.savez_compressed(path,**arrays)
    meta_path.write_text(json.dumps(dict(kernel_sha256=kernel,source_sha256=source_sha,npz_sha256=sha(path),summary=s),indent=2)+"\n",encoding="utf-8")
    print("controls",name(spec),flush=True)
    return s


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--protocol-only",action="store_true");parser.add_argument("--reuse",action="store_true");parser.add_argument("--workers",type=int,default=4);args=parser.parse_args()
    freeze()
    if args.protocol_only:print("cluster protocol frozen");return
    for folder in ("cases","controls"):(OUT/folder).mkdir(exist_ok=True)
    kernel=kernel_hash();specs=list(specifications())
    if len(specs)!=224 or len({name(s) for s in specs})!=224:raise RuntimeError("cluster case count")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(partial(run,kernel=kernel,reuse=args.reuse),specs))
    runs=pd.DataFrame([r[0] for r in results]);runs.to_csv(OUT/"runs.csv",index=False)
    all_readouts=pd.DataFrame([dict(**s,**row) for (s,read) in results for row in read]);all_readouts.to_csv(OUT/"readouts.csv",index=False)
    primary=all_readouts[(all_readouts.high==.8)&(all_readouts.dwell==10.)]
    groups=[]
    for key,g in primary.groupby(["group","point","n","bias","model","alpha","eta"]):
        finite=g.confirmation_time.dropna()
        groups.append(dict(zip(["group","point","n","bias","model","alpha","eta"],key),runs=len(g),
            n_confirmed=len(finite),n_final_single=int(g.final_single.sum()),n_later_loss=int(g.later_loss.sum()),
            median_confirmation=float(finite.median()) if len(finite) else None,
            final_candidates_min=int(g.final_candidates.min()),final_candidates_max=int(g.final_candidates.max()),
            **{f"fraction_by_{d:g}":float(g[f"confirmed_by_{d:g}"].mean()) for d in (25.,50.,100.,200.,400.,600.)}))
    pd.DataFrame(groups).to_csv(OUT/"groups.csv",index=False)
    control_specs=[s for s in specs if s["group"]=="primary" and (s["model"]=="full" or s["seed"]==SEEDS[0])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checks=list(pool.map(partial(controls,kernel=kernel,reuse=args.reuse),control_specs))
    pd.DataFrame(checks).to_csv(OUT/"controls.csv",index=False)
    summary=dict(kernel_sha256=kernel,runs=len(runs),threshold_dwell_readouts=len(all_readouts),control_cases=len(checks),
        max_scaled_endpoint_rhs=float(runs.final_scaled_rhs.max()),n_negative=int((runs.min_concentration<=0).sum()),
        primary_runs=96,primary_confirmed=int(((primary.group=="primary")&primary.confirmation_time.notna()).sum()),
        scope="Molecular selection under imposed competence and optional spatial cue; all times dimensionless, no physical deadline or fate calibration")
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":main()
