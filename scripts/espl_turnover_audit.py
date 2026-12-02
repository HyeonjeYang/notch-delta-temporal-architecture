"""Disclosed audit of existing joint-turnover results and selected solver repeats.

The original E study and kernels are unchanged. The timing contrast was identified
in existing data; this protocol is a post-result numerical check, not preregistered
biological confirmation. Reuse checksums with --reuse.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from model.fixed_point import homogeneous_fixed_point
from scripts.espl_comparison import (OUT as SOURCE, parameters, kernel_hash, readouts, measured)
from scripts.espl_followup import followup_kernel
from scripts.espl_models import integrate, mode_block, loop, jacobian, initial_state
from scripts.reviewer_models import adjacency
from stability.mode_scan import UNIQUE_MU

OUT = ROOT/'figures/data/espl_turnover_audit'
CASES = ('primary_P2_0.5_2026102301_AES_40.0_10.0',
         'allocation_P2_0.5_2026102301_AES_10.0_40.0',
         'primary_P3_0.5_2026102301_AES_10.0_10.0',
         'allocation_P3_0.5_2026102301_AES_10.0_2.5')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    OUT.mkdir(exist_ok=True)
    record = dict(version=1,
        timing='post-result; selected from existing allocation data, before new solver repeats',
        existing='72 AES cases: P2/P3, bias0.5, four paired seeds, tauS2.5/10/40 x tauE1/10/40',
        new_checks=list(CASES),
        solver=dict(methods=['BDF', 'Radau'], rtol=1e-11, atol=1e-14,
                    max_step=.25, record=.5, horizon=600., full_fields=True),
        readouts='all18 threshold/dwell/observation combinations; censoring, identity, loss and counts retained',
        linear='all54 graph modes at P2/P3 and one shared heterogeneous equilibrium; swapped tauS10,E40 and S40,E10',
        inference='matched effective mediator; no measured E(spl) protein kinetics or general optimal response-time claim',
        source_kernel_sha256=kernel_hash(), source_followup_sha256=followup_kernel(),
        audit_source_sha256=sha(__file__))
    path=OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != record:
        raise RuntimeError('Frozen joint-turnover audit changed')
    path.write_text(json.dumps(record, indent=2)+'\n', encoding='utf8')
    return record


def differences(a, b):
    fields=('winner', 'later_loss', 'final_single', 'final_winner', 'final_candidates', 'final_suppressed')
    count=0;dt=0.
    for x,y in zip(a,b):
        assert (x['observation'],x['high'],x['dwell']) == (y['observation'],y['high'],y['dwell'])
        finite=np.isfinite(x['confirmation_time']),np.isfinite(y['confirmation_time'])
        count += int(finite[0]!=finite[1] or any(x[k]!=y[k] for k in fields))
        if all(finite):dt=max(dt,abs(x['confirmation_time']-y['confirmation_time']))
    return count,dt


def source_tables(protocol):
    read=pd.read_csv(SOURCE/'readouts.csv')
    read=read[(read.model=='AES')&(read.bias==.5)&(read.seed<=2026102304)&
              read.tau_S.isin([2.5,10.,40.])&read.tau_E.isin([1.,10.,40.])]
    rows=[];hashes={}
    for name in sorted(read.name.unique()):
        path=SOURCE/'cases'/f'{name}.npz';mp=path.with_suffix('.json')
        meta=json.loads(mp.read_text())
        assert meta['kernel_sha256']==protocol['source_kernel_sha256']
        assert meta['npz_sha256']==sha(path)
        hashes[path.relative_to(ROOT).as_posix()]=sha(path)
        hashes[mp.relative_to(ROOT).as_posix()]=sha(mp)
        rr=next(x for x in meta['readouts'] if x['observation']=='NICD' and x['high']==.8 and x['dwell']==10.)
        summary=meta['summary'];final=rr;horizon=600.
        extended=SOURCE/'long_horizon'/f'{name}.npz'
        if extended.exists():
            em=json.loads(extended.with_suffix('.json').read_text())
            assert em['kernel_sha256']==protocol['source_followup_sha256']
            assert em['source_sha256']==sha(path) and em['npz_sha256']==sha(extended)
            final=next(x for x in em['readouts'] if x['observation']=='NICD' and x['high']==.8 and x['dwell']==10.)
            horizon=2400.
            for p in (extended,extended.with_suffix('.json')):hashes[p.relative_to(ROOT).as_posix()]=sha(p)
        rows.append(dict(name=name,point=summary['point'],seed=summary['seed'],
                         tau_S=summary['tau_S'],tau_E=summary['tau_E'],
                         confirmation_time=rr['confirmation_time'],candidates600=rr['final_candidates'],
                         final_candidates=final['final_candidates'],horizon=horizon,
                         later_loss=rr['later_loss']))
    frame=pd.DataFrame(rows)
    assert len(frame)==72
    frame.to_csv(OUT/'selected_readouts.csv',index=False)
    grouped=frame.groupby(['point','tau_S','tau_E']).agg(
        starts=('seed','size'),confirmed=('confirmation_time','count'),
        time_median=('confirmation_time','median'),time_min=('confirmation_time','min'),
        time_max=('confirmation_time','max'),final_candidates_min=('final_candidates','min'),
        final_candidates_max=('final_candidates','max')).reset_index()
    assert (grouped.starts==4).all()
    grouped.to_csv(OUT/'groups.csv',index=False)
    return frame,hashes


def repeated(name, protocol, reuse):
    folder=OUT/'controls';folder.mkdir(exist_ok=True)
    target=folder/f'{name}.npz';mp=target.with_suffix('.json')
    source=SOURCE/'cases'/f'{name}.npz'
    if reuse and target.exists() and mp.exists():
        meta=json.loads(mp.read_text())
        assert meta['protocol_sha256']==sha(OUT/'protocol.json') and meta['source_sha256']==sha(source)
        assert meta['npz_sha256']==sha(target)
        return meta['summary']
    z=np.load(source);meta=json.loads(source.with_suffix('.json').read_text())
    s=meta['summary'];p=parameters(s['point'],s['tau_S']);W=adjacency((9,9));m=z['competence'];ids=z['cluster_ids']
    arrays={};results=[];summ=dict(name=name);reference=meta['readouts'];clock=time.perf_counter()
    for method in ('BDF','Radau'):
        f,t,_=integrate(z['initial'],p,W,m,'AES',s['tau_E'],method=method,tight=True,max_step=.25)
        assert np.array_equal(t,z['times'])
        signals=measured(f,p,m,'AES',ids);rr=readouts(t,signals,p)
        mismatch,dt=differences(reference,rr)
        prod=max(float(np.max(abs(signals[k]-z['cluster_'+k])/np.maximum(1.,abs(signals[k])))) for k in signals)
        summ[method+'_source_cluster_error']=prod
        summ[method+'_readout_disagreements']=mismatch
        summ[method+'_confirmation_difference']=dt
        arrays[method+'_fields']=f;arrays[method+'_times']=t
        results.append((f,rr))
        print(name,method,'readout differences',mismatch,'time difference',dt,flush=True)
    summ['complete_trajectory_error']=float(np.max(abs(results[0][0]-results[1][0])/np.maximum(1.,abs(results[1][0]))))
    summ['solver_readout_disagreements'],summ['solver_confirmation_difference']=differences(results[0][1],results[1][1])
    summ['elapsed_seconds']=time.perf_counter()-clock
    np.savez_compressed(target,**arrays)
    mp.write_text(json.dumps(dict(protocol_sha256=sha(OUT/'protocol.json'),source_sha256=sha(source),
                                 npz_sha256=sha(target),summary=summ),indent=2)+'\n',encoding='utf8')
    return summ


def pole_error(a,b):
    i,j=linear_sum_assignment(abs(a[:,None]-b[None,:]))
    return float(np.max(abs(a[i]-b[j])/np.maximum(1.,abs(a[i]))))


def linear_checks():
    errors=[];saved={};w=np.r_[0.,np.geomspace(1e-6,1e4,1000)]
    for point in ('P2','P3'):
        p=parameters(point,10.);q=parameters(point,40.);fp=homogeneous_fixed_point(p)
        for mu in UNIQUE_MU:
            a=np.linalg.eigvals(mode_block(mu,fp,p,'AES',40.))
            b=np.linalg.eigvals(mode_block(mu,fp,q,'AES',10.))
            x=loop(1j*w,mu,fp,p,'AES',40.);y=loop(1j*w,mu,fp,q,'AES',10.)
            errors.append(dict(point=point,mu=mu,pole_error=pole_error(a,b),
                               loop_error=float(np.max(abs(x-y)/np.maximum(1.,abs(x))))))
            saved[f'{point}_{mu}_first']=a;saved[f'{point}_{mu}_swapped']=b
    # A genuine steady heterogeneous reference, not the drifting time-600 state.
    name='allocation_P2_0.5_2026102301_AES_10.0_40.0'
    path=SOURCE/'long_horizon'/f'{name}.npz'
    if not path.exists():path=SOURCE/'cases'/f'{name}.npz'
    z=np.load(path);m=np.load(SOURCE/'cases'/f'{name}.npz')['competence'];W=adjacency((9,9))
    final=z['final'];p=parameters('P2',10.);q=parameters('P2',40.)
    # Map the same D,N,A equilibrium into both five-state descriptions.
    a=initial_state(final[:3],p,m,'AES');b=initial_state(final[:3],q,m,'AES')
    from scripts.espl_models import rhs
    residual=max(float(np.max(abs(rhs(0,a.ravel(),p,W,m,'AES',40.)))),
                 float(np.max(abs(rhs(0,b.ravel(),q,W,m,'AES',10.)))))
    assert residual<1e-7
    pa=np.linalg.eigvals(jacobian(a.ravel(),p,W,m,'AES',40.).toarray())
    pb=np.linalg.eigvals(jacobian(b.ravel(),q,W,m,'AES',10.).toarray())
    saved['heterogeneous_first']=pa;saved['heterogeneous_swapped']=pb
    pd.DataFrame(errors).to_csv(OUT/'linear_checks.csv',index=False)
    np.savez_compressed(OUT/'matched_poles.npz',**saved)
    return dict(max_mode_pole_error=max(x['pole_error'] for x in errors),
                max_loop_error=max(x['loop_error'] for x in errors),
                heterogeneous_residual=residual,heterogeneous_pole_error=pole_error(pa,pb))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reuse',action='store_true');args=parser.parse_args()
    protocol=freeze();table,hashes=source_tables(protocol)
    np.testing.assert_array_equal(np.load(SOURCE/'cases'/f'{CASES[0]}.npz')['initial'],
                                  np.load(SOURCE/'cases'/f'{CASES[1]}.npz')['initial'])
    controls=pd.DataFrame([repeated(name,protocol,args.reuse) for name in CASES])
    controls.to_csv(OUT/'controls.csv',index=False)
    result=linear_checks()
    result.update(selected_existing_cases=72,new_solver_trajectories=8,
                  readout_comparisons=4*2*18,readout_disagreements=int(sum(controls[m+'_readout_disagreements'].sum() for m in ('BDF','Radau'))),
                  max_confirmation_difference=max(controls[m+'_confirmation_difference'].max() for m in ('BDF','Radau')),
                  max_complete_solver_error=float(controls.complete_trajectory_error.max()),
                  max_production_cluster_error=max(float(controls[m+'_source_cluster_error'].max()) for m in ('BDF','Radau')),
                  protocol_sha256=sha(OUT/'protocol.json'),inputs_sha256=hashes,
                  unchanged_original_kernel_sha256=kernel_hash(),policy=protocol['timing'])
    assert result['max_confirmation_difference']==0 and result['readout_disagreements']==0
    assert result['max_mode_pole_error']<1e-9 and result['max_loop_error']<1e-10
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='inputs_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
