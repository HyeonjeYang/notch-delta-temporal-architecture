"""Disclosed post-result extension of the joint-turnover comparison.

Freeze with --protocol-only before computing. Original scientific kernels remain
unchanged. Existing baseline/slow-E runs are reused only after checksum and exact
initial-field checks; all new failures and censored outcomes are retained.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from model.params import NotchDeltaParams
from model.fixed_point import homogeneous_fixed_point
from scripts.espl_robustness import (base, settings, signals, observation_rows,
    drift, specifications as old_specs, name as old_name, kernel_hash as old_kernel)
from scripts.espl_robustness_models import initial_state, integrate
from scripts.espl_models import mode_block, loop
from scripts.cluster_selection import BACKGROUND, SIDE
from stability.mode_scan import UNIQUE_MU

OUT = ROOT/'figures/data/joint_turnover_robustness'
SOURCE = ROOT/'figures/data/espl_robustness'
ARMS = {'base': (1., 1.), 'slow_E': (1., 4.),
        'slow_S': (4., 1.), 'fast_S': (.25, 1.)}  # tauS,tauE / original tauS


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def specs():
    originals = [s for s in old_specs() if s['group']=='neighborhood' and
                 s['model']=='AES' and s['E_ratio']==1.]
    for original in originals:
        for arm in ARMS:
            yield dict(group='neighborhood', original=original, arm=arm,
                       stress='none', amplitude=1e-4)
    for point in ('P2', 'P3'):
        for bias in (.5, 2.):
            for seed in (2026102401, 2026102402):
                for stress in ('noise_0.01', 'noise_0.1', 'hill_1', 'hill_2', 'downstream_IC'):
                    original = dict(group='reference', point=point, parameter_id=point+'_base',
                        params=dataclasses.asdict(base(point)), bias=bias, seed=seed,
                        model='AES', E_ratio=1., n=7, induction='linear',
                        induction_n=1., K_ratio=1., E_factor=1.)
                    if stress.startswith('hill'):
                        original.update(induction='hill', induction_n=float(stress[-1]))
                    for arm in ARMS:
                        yield dict(group='stress', original=original, arm=arm, stress=stress,
                            amplitude=float(stress.split('_')[1]) if stress.startswith('noise') else 1e-4)


def name(s): return s['group']+'_'+hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()[:20]


def selected(s):
    o=s['original']
    if o['bias']!=.5 or o['seed']!=2026102401: return False
    return ((s['group']=='neighborhood' and o['parameter_id'].endswith('_00') and
             s['arm'] in ('slow_S','fast_S')) or
            (s['group']=='stress' and s['stress'] in ('hill_2','downstream_IC') and s['arm']=='slow_S'))


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    design=list(specs()); assert len(design)==928 and sum(map(selected,design))==8
    protocol=dict(version=1, timing='post-result robustness extension; frozen before new trajectories',
        motivation='Extend previously identified joint-turnover contrasts without retuning anchors or outcomes',
        arms={k:dict(tau_S_over_original=v[0],tau_E_over_original=v[1]) for k,v in ARMS.items()},
        compensation='lam_ASC and d_ASC both divided by tauS multiplier; all equilibria and DC gains unchanged',
        neighborhood='existing48 all13-parameter LHS vectors,0.8..1.25 anchor; two paired seeds and biases0.5/2',
        existing_cases=384,new_cases=544,total_cases=928,
        stress='both anchors/biases/seeds: relative DNA amplitudes0.01/0.1; matched Hill H exponent1/2 K=A_hom; E0=H(0.25 A0),S0=4q(A0)',
        initial='same physical D,N,A,S across arms; same encoded E within each induction law; PCG64 centred/max-normalised uniform',
        solver='unchanged analytic-Jacobian BDF rtol1e-9 atol1e-12 cap0.5 record0.5 T600',
        extension='every scaled endpoint residual>=1e-7 continues to2400, independent of readout; retain600 outcomes',
        numerical='eight fixed cases (first vector per anchor fastS/slowS; Hill2/independentIC per anchor slowS), each tightBDF andRadau1e-11/1e-14 cap0.25, full trajectories to final horizon',
        linear='all48 neighborhood vectors/all54 modes: exchanged time constants preserve poles and loop; equilibrium/static ratios checked',
        readouts='all18 original observation/threshold/dwell combinations, primary NICD0.8/10; censored times remain missing; later loss retained',
        inference='parameter vectors are units; report both directions and ties; paired timing only with both maintained, with denominator; no biological probability or universal directional claim',
        script_sha256=sha(__file__), original_kernel_sha256=old_kernel(),
        original_protocol_sha256=sha(SOURCE/'protocol.json'))
    for filename,value in [('protocol.json',protocol),('designs.json',design)]:
        path=OUT/filename
        if path.exists() and json.loads(path.read_text())!=value: raise RuntimeError('frozen input changed: '+filename)
        if not path.exists(): path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
    for folder in ('cases','controls'): (OUT/folder).mkdir(exist_ok=True)
    return design,protocol


def configuration(s):
    o=dict(s['original']); original=NotchDeltaParams(**o['params'])
    sm,em=ARMS[s['arm']]
    p=dataclasses.replace(original,lam_ASC=original.lam_ASC/sm,d_ASC=original.d_ASC/sm)
    o['params']=dataclasses.asdict(p);o['E_ratio']=em/sm
    p,ids,m,W,K,tau,args=settings(o)
    # Compute the original background once per case, ensuring bitwise equal fields across arms.
    bg=homogeneous_fixed_point(dataclasses.replace(original,lam_ASC=original.lam_ASC*BACKGROUND))
    xi=np.random.Generator(np.random.PCG64(o['seed'])).uniform(-1,1,(3,SIDE*SIDE))
    xi-=xi.mean(axis=1,keepdims=True);xi/=abs(xi).max(axis=1,keepdims=True)
    initial=initial_state(bg[:3,None]*(1+s['amplitude']*xi),original,m,'AES',o['induction'],K,o['induction_n'],
                          .25 if s['stress']=='downstream_IC' else 1.)
    if s['stress']=='downstream_IC': initial[-1]*=4.
    return p,ids,m,args,initial


def record(times,fields,s,p,ids,m,args):
    obs=signals(fields,p,m,'AES',args[5],args[6],args[7],ids)
    rows=[]
    for horizon in sorted(set((600.,float(times[-1])))):
        mask=times<=horizon
        rows.extend(dict(horizon=horizon,**r) for r in observation_rows(times[mask],{k:v[mask] for k,v in obs.items()},p))
    return obs,rows


def run(s,protocol,reuse=False):
    path=OUT/'cases'/(name(s)+'.npz');mp=path.with_suffix('.json')
    if reuse and mp.exists():
        meta=json.loads(mp.read_text())
        if meta['protocol_sha256']!=sha(OUT/'protocol.json'): raise RuntimeError('changed protocol')
        if meta['summary']['status']=='complete':
            if meta['npz_sha256']!=sha(path): raise RuntimeError('changed case')
            return meta
        return meta  # failures retained; an explicit non-reuse run is required to retry
    start=time.perf_counter();o=s['original']
    summary=dict(name=name(s),group=s['group'],point=o['point'],parameter_id=o['parameter_id'],
        bias=o['bias'],seed=o['seed'],arm=s['arm'],stress=s['stress'])
    meta=dict(protocol_sha256=sha(OUT/'protocol.json'),specification=s,summary=summary)
    try:
        p,ids,m,args,initial=configuration(s)
        reusable=s['group']=='neighborhood' and s['arm'] in ('base','slow_E')
        if reusable:
            source=dict(o,E_ratio=ARMS[s['arm']][1]);src=SOURCE/'cases'/(old_name(source)+'.npz')
            source_meta=json.loads(src.with_suffix('.json').read_text())
            if source_meta['kernel_sha256']!=protocol['original_kernel_sha256'] or source_meta['npz_sha256']!=sha(src):
                raise RuntimeError('changed source case')
            z=np.load(src)
            if not np.array_equal(initial,z['initial']): raise RuntimeError('unmatched reused initial fields')
            meta.update(source_path=src.relative_to(ROOT).as_posix(),source_sha256=sha(src),
                        source_meta_sha256=sha(src.with_suffix('.json')),readouts=source_meta['readouts'])
            np.savez_compressed(path,initial=initial,final=z['final'],times=z['times'],
                                **{k:z[k] for k in z.files if k.startswith('cluster_')})
            summary.update({k:source_meta['summary'][k] for k in ('extended','final_horizon','drift600','final_scaled_rhs')})
            summary['reused']=True
        else:
            fields,times,stats=integrate(initial,*args);d600=drift(fields[-1],args)
            extended=d600>=1e-7
            if extended:
                f2,t2,_=integrate(fields[-1],*args,start=600.,end=2400.)
                fields=np.concatenate((fields,f2[1:]));times=np.r_[times,t2[1:]]
            obs,rows=record(times,fields,s,p,ids,m,args)
            np.savez_compressed(path,initial=initial,final=fields[-1],times=times,
                **{'cluster_'+k:v for k,v in obs.items()},**({'fields':fields} if selected(s) else {}))
            summary.update(reused=False,extended=bool(extended),final_horizon=float(times[-1]),drift600=d600,
                final_scaled_rhs=drift(fields[-1],args),minimum_accepted_field=float(fields.min()),**stats)
            meta['readouts']=rows
        summary.update(status='complete',elapsed_seconds=time.perf_counter()-start)
        meta['npz_sha256']=sha(path)
    except Exception as exc:
        summary.update(status='failed',error=repr(exc),elapsed_seconds=time.perf_counter()-start)
        meta.update(readouts=[],traceback=traceback.format_exc())
    mp.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    return meta


def numerical(s,reuse=False):
    path=OUT/'controls'/(name(s)+'.npz');mp=path.with_suffix('.json');src=OUT/'cases'/(name(s)+'.npz')
    if reuse and mp.exists():
        meta=json.loads(mp.read_text())
        if meta['source_sha256']!=sha(src) or meta['npz_sha256']!=sha(path): raise RuntimeError('changed control')
        return meta['summary']
    p,ids,m,args,initial=configuration(s);z=np.load(src);base_fields=z['fields'];times=z['times']
    _,original=record(times,base_fields,s,p,ids,m,args)
    stored={};row=dict(name=name(s),point=s['original']['point'],arm=s['arm'],stress=s['stress'])
    for method in ('BDF','Radau'):
        f,t,_=integrate(initial,*args,end=float(times[-1]),tight=True,method=method)
        _,rr=record(t,f,s,p,ids,m,args);differences=0;dt=0.
        for a,b in zip(original,rr):
            finite=[np.isfinite(x['confirmation_time']) for x in (a,b)]
            differences+=int(finite[0]!=finite[1] or any(a[k]!=b[k] for k in
                ('winner','later_loss','final_single','final_winner','final_candidates','final_suppressed')))
            if all(finite): dt=max(dt,abs(a['confirmation_time']-b['confirmation_time']))
        row[method+'_scaled_error']=float(np.max(abs(f-base_fields)/np.maximum(1.,abs(f))))
        row[method+'_readout_disagreements']=differences;row[method+'_comparisons']=len(rr)
        row[method+'_maximum_time_change']=dt;stored[method+'_fields']=f
    np.savez_compressed(path,times=times,**stored)
    mp.write_text(json.dumps(dict(source_sha256=sha(src),npz_sha256=sha(path),summary=row),indent=2)+'\n',encoding='utf8')
    return row


def linear_checks(design):
    vectors={s['original']['parameter_id']:s['original'] for s in design if s['group']=='neighborhood'}
    rows=[]
    for pid,o in vectors.items():
        p=NotchDeltaParams(**o['params']);q=dataclasses.replace(p,lam_ASC=p.lam_ASC/4,d_ASC=p.d_ASC/4)
        fp=homogeneous_fixed_point(p);fq=homogeneous_fixed_point(q);tau=1/p.d_ASC
        error=0.;freqerror=0.
        for mu in UNIQUE_MU:
            a=np.linalg.eigvals(mode_block(mu,fp,p,'AES',4*tau));b=np.linalg.eigvals(mode_block(mu,fq,q,'AES',tau))
            i,j=linear_sum_assignment(abs(a[:,None]-b[None,:]));error=max(error,float(max(abs(a[i]-b[j]))/max(1.,max(abs(a)))))
            ss=1j*np.logspace(-6,3,200)
            aa=loop(ss,mu,fp,p,'AES',4*tau);bb=loop(ss,mu,fq,q,'AES',tau)
            freqerror=max(freqerror,float(np.max(abs(aa-bb)/np.maximum(1.,abs(aa)))))
        rows.append(dict(parameter_id=pid,equilibrium_error=float(np.max(abs(fp-fq))),
            pole_error=error,loop_error=freqerror,static_ratio_error=abs(p.lam_ASC/p.d_ASC-q.lam_ASC/q.d_ASC)))
    pd.DataFrame(rows).to_csv(OUT/'linear_checks.csv',index=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--protocol-only',action='store_true')
    parser.add_argument('--reuse',action='store_true');parser.add_argument('--workers',type=int,default=4)
    cli=parser.parse_args();design,protocol=freeze()
    if cli.protocol_only: print('Frozen928 cases:384verified existing +544new;8x2solver repeats',flush=True);return
    with ProcessPoolExecutor(max_workers=cli.workers) as pool:
        results=[]
        for i,meta in enumerate(pool.map(partial(run,protocol=protocol,reuse=cli.reuse),design),1):
            results.append(meta)
            if i%32==0: print(f'production {i}/928; failures {sum(x["summary"]["status"]!="complete" for x in results)}',flush=True)
    runs=pd.DataFrame([m['summary'] for m in results]);runs.to_csv(OUT/'runs.csv',index=False)
    pd.DataFrame([dict(**m['summary'],**r) for m in results for r in m['readouts']]).to_csv(OUT/'readouts.csv',index=False)
    if any(runs.status!='complete'): raise RuntimeError('production failures retained; inspect before analysis')
    linear_checks(design)
    with ProcessPoolExecutor(max_workers=cli.workers) as pool:
        controls=list(pool.map(partial(numerical,reuse=cli.reuse),[s for s in design if selected(s)]))
    pd.DataFrame(controls).to_csv(OUT/'controls.csv',index=False)
    if sha(__file__)!=protocol['script_sha256'] or old_kernel()!=protocol['original_kernel_sha256']:
        raise RuntimeError('source changed during computation')
    manifest=dict(status='complete',protocol_sha256=sha(OUT/'protocol.json'),cases=len(runs),
        reused=int(runs.reused.sum()),new=int((~runs.reused).sum()),failures=0,source_changed_during_run=False,
        artifacts={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'})
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print('complete',flush=True)


if __name__=='__main__': main()
