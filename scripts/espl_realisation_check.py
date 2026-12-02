"""Disclosed exact-realization control motivated by structural-model analysis.

H(A)=1-hS(A), E=1-S/C, C=m*lamS/dS: tauE=tauS gives exactly the
AS dynamics in E coordinates. This is an analytic counterexample to unique
memory-location inference, not a fitted E(spl) induction claim.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,json,hashlib,sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from model.params import NotchDeltaParams
from scripts.espl_robustness import OUT,specifications,name,settings,signals,observation_rows
from scripts.espl_robustness_models import integrate
from scripts.reviewer_protocol import sha


def kernel():
    paths=[Path(__file__),ROOT/'scripts/espl_robustness_models.py']
    return hashlib.sha256(''.join(p.read_text(encoding='utf-8') for p in paths).encode()).hexdigest()


def freeze():
    folder=OUT/'exact_realisation';folder.mkdir(exist_ok=True)
    chosen=[s for s in specifications() if s['group']=='reference' and s['model']=='AS']
    plan=dict(timing='additional analytic realization check, specified after the robustness design; all original conditions/results retained',
              identity='C_i=m_i lamS/dS; H(A)=1-hS(A), E_i=1-S_i/C_i; tauE=1/dS; S=C_i(1-E_i). Exactly conjugate D,N,A,S dynamics for all trajectories in0<S<C.',
              cases=[name(s) for s in chosen],simulations=16,solver='tight BDF1e-11/1e-14 cap0.25; same initial physical fields/horizon as AS reference',
              independent='tight Radau for first seed, both points and biases:4; compare D/N/A/S all cluster records and full-network endpoints',
              interpretation='existence of a statically matched nonlinear E realization, not evidence it is biological or a new realization theorem')
    path=folder/'protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=plan:raise RuntimeError('changed exact realization protocol')
    if not path.exists():path.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    return folder,chosen


def run(s,reuse=False):
    folder,_=freeze();src=OUT/'cases'/(name(s)+'.npz');target=folder/(name(s)+'.npz');mp=target.with_suffix('.json')
    if reuse and mp.exists():
        meta=json.loads(mp.read_text(encoding='utf-8'))
        if meta['kernel_sha256']!=kernel() or meta['source_sha256']!=sha(src) or meta['npz_sha256']!=sha(target):raise RuntimeError('stale exact realization')
        return meta['summary']
    z=np.load(src);p,ids,m,W,_,_,_=settings(s);C=m*p.lam_ASC/p.d_ASC
    initial=np.vstack([z['initial'][:3],1-z['initial'][3]/C]);horizon=float(z['times'][-1])
    row=dict(name=name(s),point=s['point'],bias=s['bias'],seed=s['seed']);stored={}
    methods=['BDF','Radau'] if s['seed']==2026102401 else ['BDF']
    for method in methods:
        f,t,_=integrate(initial,p,W,m,'AE',1/p.d_ASC,'hill',p.Kd,p.n_ASC,end=horizon,tight=True,method=method)
        obs=signals(f,p,m,'AE','hill',p.Kd,p.n_ASC,ids)
        error=max(float(np.max(abs(obs[k]-z['cluster_'+k])/np.maximum(1.,abs(z['cluster_'+k])))) for k in ('D','N','A','S'))
        physical=np.vstack([f[-1,:3],C*(1-f[-1,3])])
        end_error=float(np.max(abs(physical-z['final'])/np.maximum(1.,abs(z['final']))))
        row[method+'_scaled_trajectory_error']=error;row[method+'_scaled_endpoint_error']=end_error
        stored[method+'_final']=f[-1]
        for k,v in obs.items():stored[method+'_cluster_'+k]=v
    np.savez_compressed(target,times=t,initial=initial,**stored)
    mp.write_text(json.dumps(dict(kernel_sha256=kernel(),source_sha256=sha(src),npz_sha256=sha(target),summary=row),indent=2)+'\n',encoding='utf-8')
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--protocol-only',action='store_true');parser.add_argument('--reuse',action='store_true');parser.add_argument('--workers',type=int,default=4);a=parser.parse_args()
    folder,specs=freeze()
    if a.protocol_only:print('Exact-realization protocol frozen before verification trajectories');return
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(partial(run,reuse=a.reuse),specs))
    import pandas as pd
    d=pd.DataFrame(rows);d.to_csv(folder/'checks.csv',index=False)
    summary=dict(kernel_sha256=kernel(),cases=len(d),independent_Radau=int(d.Radau_scaled_trajectory_error.notna().sum()),
                 max_scaled_trajectory_error=float(d[['BDF_scaled_trajectory_error','Radau_scaled_trajectory_error']].max().max()),
                 max_scaled_endpoint_error=float(d[['BDF_scaled_endpoint_error','Radau_scaled_endpoint_error']].max().max()))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
