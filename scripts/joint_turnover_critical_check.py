"""Disclosed post-result solver check of first selection/time counterexamples.

Deterministic selection rule, frozen selected inputs before new integrations.
Production comparisons use stored cluster trajectories and whole-network endpoints;
tight-BDF/Radau comparisons use complete recorded network fields.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scripts.joint_turnover_robustness import (OUT,sha,specs,name,configuration,record,integrate)
from scripts.espl_robustness_models import jacobian
from scripts.espl_robustness import drift


def freeze():
    pair=pd.read_csv(OUT/'paired_readouts.csv')
    pair=pair[(pair.group=='neighborhood')&(pair.observation=='NICD')&(pair.high==.8)&(pair.dwell==10.)&(pair.contrast=='swap')]
    order=['point','bias','parameter_id','seed'];chosen=[]
    for kind,subset in [('selection',pair[pair.selection_direction!=0]),('reverse_time',pair[pair.time_difference_b_minus_a<0])]:
        if len(subset):
            row=subset.sort_values(order).iloc[0]
            chosen.extend(dict(kind=kind,name=row['name_'+arm]) for arm in ('a','b'))
    protocol=dict(timing='post-result numerical followup; selected before these new repeat trajectories',
        rule='first lexicographic point/bias/parameter_id/seed swapped pair with maintained-selection change, and first eligible negative timing difference; both allocations',
        scope='production: cluster and complete endpoint; tight BDF vs Radau: all cells/species/records',
        solver='BDF/Radau1e-11/1e-14 cap0.25 record0.5 through original final horizon',
        spectra='complete405-state Jacobians of both allocations at each stored critical endpoint; residuals retained',
        selected=chosen,script_sha256=sha(__file__),production_protocol_sha256=sha(OUT/'protocol.json'),
        inputs={str((OUT/'cases'/(r['name']+ext)).relative_to(OUT)):sha(OUT/'cases'/(r['name']+ext)) for r in chosen for ext in ('.json','.npz')})
    folder=OUT/'critical_controls';folder.mkdir(exist_ok=True);path=folder/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:raise RuntimeError('changed critical-check protocol')
    if not path.exists():path.write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    return chosen


def run(item,reuse=False):
    folder=OUT/'critical_controls';path=folder/(item['name']+'.npz');mp=path.with_suffix('.json')
    src=OUT/'cases'/(item['name']+'.npz');proto=sha(folder/'protocol.json')
    if reuse and mp.exists():
        meta=json.loads(mp.read_text())
        if meta['protocol_sha256']!=proto or meta['source_sha256']!=sha(src) or meta['npz_sha256']!=sha(path):raise RuntimeError('changed critical control')
        return meta['summary']
    s=next(s for s in specs() if name(s)==item['name']);p,ids,m,args,initial=configuration(s)
    z=np.load(src);times=z['times'];production=json.loads(src.with_suffix('.json').read_text())['readouts']
    row=dict(**item,horizon=float(times[-1]));stored={};fields=[]
    for method in ('BDF','Radau'):
        f,t,_=integrate(initial,*args,tight=True,method=method,end=float(times[-1]))
        obs,rr=record(t,f,s,p,ids,m,args);changed=0;dt=0.
        for a,b in zip(production,rr):
            finite=[np.isfinite(x['confirmation_time']) for x in (a,b)]
            changed+=int(finite[0]!=finite[1] or any(a[k]!=b[k] for k in ('winner','later_loss','final_single','final_winner','final_candidates','final_suppressed')))
            if all(finite):dt=max(dt,abs(a['confirmation_time']-b['confirmation_time']))
        row[method+'_readout_comparisons']=len(rr);row[method+'_readout_disagreements']=changed
        row[method+'_maximum_time_change']=dt
        row[method+'_production_cluster_error']=max(float(np.max(abs(v-z['cluster_'+k])/np.maximum(1.,abs(v)))) for k,v in obs.items())
        row[method+'_production_endpoint_error']=float(np.max(abs(f[-1]-z['final'])/np.maximum(1.,abs(f[-1]))))
        fields.append(f);stored[method+'_fields']=f
    row['tight_complete_trajectory_error']=float(np.max(abs(fields[0]-fields[1])/np.maximum(1.,abs(fields[1]))))
    other=dict(s,arm='slow_S' if s['arm']=='slow_E' else 'slow_E')
    _,_,_,opposite_args,_=configuration(other);endpoint=z['final']
    ev=np.linalg.eigvals(jacobian(endpoint.ravel(),*args).toarray())
    opposite_ev=np.linalg.eigvals(jacobian(endpoint.ravel(),*opposite_args).toarray())
    i,j=linear_sum_assignment(abs(ev[:,None]-opposite_ev[None,:]))
    row.update(complete_pole_exchange_error=float(max(abs(ev[i]-opposite_ev[j]))/max(1.,max(abs(ev)))),
        leading_complete_pole=float(ev.real.max()),endpoint_residual=drift(endpoint,args),
        opposite_endpoint_residual=drift(endpoint,opposite_args))
    stored.update(complete_poles=ev,opposite_allocation_poles=opposite_ev)
    np.savez_compressed(path,times=times,**stored)
    mp.write_text(json.dumps(dict(protocol_sha256=proto,source_sha256=sha(src),npz_sha256=sha(path),summary=row),indent=2)+'\n',encoding='utf8')
    return row


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reuse',action='store_true');parser.add_argument('--protocol-only',action='store_true')
    cli=parser.parse_args();chosen=freeze()
    if cli.protocol_only:print(json.dumps(chosen,indent=2));return
    with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(partial(run,reuse=cli.reuse),chosen))
    df=pd.DataFrame(rows);df.to_csv(OUT/'critical_controls.csv',index=False)
    summary=dict(cases=len(rows),integrations=2*len(rows),
        readout_comparisons=int(df.filter(regex='_readout_comparisons$').sum().sum()),
        readout_disagreements=int(df.filter(regex='_readout_disagreements$').sum().sum()),
        maximum_recorded_time_change=float(df.filter(regex='_maximum_time_change$').max().max()),
        maximum_complete_tight_solver_error=float(df.tight_complete_trajectory_error.max()),
        maximum_production_cluster_error=float(df.filter(regex='_production_cluster_error$').max().max()),
        maximum_production_endpoint_error=float(df.filter(regex='_production_endpoint_error$').max().max()),
        maximum_complete_pole_exchange_error=float(df.complete_pole_exchange_error.max()),
        largest_leading_complete_pole=float(df.leading_complete_pole.max()),
        maximum_endpoint_residual=float(df[['endpoint_residual','opposite_endpoint_residual']].max().max()),
        protocol_sha256=sha(OUT/'critical_controls/protocol.json'))
    (OUT/'critical_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
