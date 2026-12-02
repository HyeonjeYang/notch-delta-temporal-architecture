"""Verify D/ASC/activated-Notch fields for a fixed paired example.

The first neighbourhood vector and first seed at weak-bias P3 are selected
lexically, without searching for the largest spatial difference.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from model.params import NotchDeltaParams
from scripts.cluster_selection import patch,molecular_states,confirmation
from scripts.reviewer_models import adjacency
from scripts.espl_robustness_models import unpack,integrate,rhs
from geometry.lattice import NEIGHBOR_OFFSETS
OUT=ROOT/'output/paper_2026_11'
def main():
    base=ROOT/'figures/data/espl_robustness'
    r=pd.read_csv(base/'verified_readouts.csv')
    r=r[(r.group=='neighborhood')&(r.point=='P3')&(r.bias==.5)&(r.high==.8)&(r.dwell==10)&(r.observation=='NICD')]
    r=r[r.model.isin(['AS','AE'])].sort_values(['parameter_id','seed','model','horizon'])
    pid=r.parameter_id.iloc[0]; seed=int(r[r.parameter_id==pid].seed.min())
    selected=r[(r.parameter_id==pid)&(r.seed==seed)].drop_duplicates('model',keep='last')
    pars=pd.read_csv(base/'nonlinear_parameters.csv').set_index('parameter_id').loc[pid]
    p=NotchDeltaParams(**{k:float(pars[k]) for k in NotchDeltaParams.__dataclass_fields__})
    ids,m,_=patch(7,.5); W=adjacency((9,9)); offsets=[(0,0),*NEIGHBOR_OFFSETS]
    target=OUT/'source_data/molecular_patterns';target.mkdir(parents=True,exist_ok=True)
    rows,series,report=[],[],[]
    for r in selected.itertuples():
        path=base/'cases'/f'{r.name}.npz'; meta=json.loads(path.with_suffix('.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['npz_sha256']
        z=np.load(path); f=z['fields']; ts=z['times']; tau=r.E_ratio/p.d_ASC
        # AE's fourth state is E, not S: always reconstruct observables explicitly.
        obs=np.array([np.stack(unpack(y,p,m,r.model)[:3]+(unpack(y,p,m,r.model)[4],)) for y in f])
        np.testing.assert_allclose(obs[:,3,ids],z['cluster_S'],rtol=1e-12,atol=1e-14)
        ident,count,supp=molecular_states(obs[:,3,ids],obs[:,2,ids],p)
        conf,who,lost=confirmation(ts,ident,10.)
        assert count[-1]==r.final_candidates and (ident[-1]>=0)==r.final_single
        fresh,times,_=integrate(z['initial'],p,W,m,r.model,tau,tight=True,method='Radau',end=float(ts[-1]))
        freshobs=np.array([np.stack(unpack(y,p,m,r.model)[:3]+(unpack(y,p,m,r.model)[4],)) for y in fresh])
        err=float(np.max(abs(freshobs-obs)/np.maximum(1,abs(obs))))
        fi,fc,fs=molecular_states(freshobs[:,3,ids],freshobs[:,2,ids],p)
        np.testing.assert_array_equal(fc,count)
        np.testing.assert_array_equal(fi,ident)
        assert err<1e-5
        for cell,(idx,(dr,dc)) in enumerate(zip(ids,offsets)):
            rows.append(dict(model=r.model,cell=cell,lattice_index=int(idx),dr=dr,dc=dc,D=obs[-1,0,idx],N=obs[-1,1,idx],A=obs[-1,2,idx],S=obs[-1,3,idx],Kd=p.Kd,source=r.name))
            for k,t in enumerate(ts):
                series.append(dict(model=r.model,cell=cell,time=t,D=obs[k,0,idx],A=obs[k,2,idx],S=obs[k,3,idx],Kd=p.Kd))
        report.append(dict(model=r.model,source=r.name,sha256=meta['npz_sha256'],final_candidates=int(count[-1]),final_suppressed=int(supp[-1]),confirmation_time=float(conf) if np.isfinite(conf) else None,
            horizon=float(ts[-1]),stored_scaled_residual=float(meta['summary']['final_scaled_rhs']),independent_Radau_max_scaled_observable_error=err,
            candidate_and_identity_grid_disagreements=0,observable_definition='AS fourth state is S; AE fourth state is E, and S=q(E) is reconstructed.'))
        print(report[-1],flush=True)
    pd.DataFrame(rows).to_csv(target/'endpoint_fields.csv',index=False)
    pd.DataFrame(series).to_csv(target/'timecourses.csv',index=False)
    (OUT/'molecular_pattern_audit.json').write_text(json.dumps(dict(parameter_id=pid,seed=seed,bias=.5,params=p.__dict__,selection='Lexically first P3 weak-bias neighbourhood vector, first seed; illustrative paired example, not a population estimate.',cases=report),indent=2),encoding='utf8')
if __name__=='__main__':main()
