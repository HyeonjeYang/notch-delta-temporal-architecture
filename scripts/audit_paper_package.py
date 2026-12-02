"""Read-only numerical checks before authoring the 2026-11 paper package."""
from pathlib import Path
import sys, json, dataclasses, hashlib
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.params import P0, NotchDeltaParams
from model.fixed_point import homogeneous_fixed_point
from model.jacobian import jacobian_block
from model.cascade import plant_entries, chain_blocks, dc_gain, peak_gain, leading, classify
from control.root_locus import critical_lam_N
from scripts.pathway_resolution import designs, summarise, MUS

def main():
    out = ROOT/'output/paper_2026_11'
    out.mkdir(parents=True, exist_ok=True)
    data = ROOT/'figures/data'
    result = {'date':'2026-11-01', 'scope':'All operating-point finite-chain poles; all 64000 stored sample summary rows; independently recomputed poles on 16 fixed points per design at depths 1,4,8,32. Pure-delay rightmost-root completeness is not certified and no delay-limit numerical claims are used.'}
    crit = critical_lam_N(-3., P0)
    result['critical_point'] = {k:float(v) for k,v in crit.items()}
    ops = pd.read_csv(data/'pathway_resolution/operating_points.csv')
    err = []
    for name, g in ops[np.isfinite(ops.n)].groupby('point'):
        p = dataclasses.replace(P0, lam_N={'P0':1.,'P2':2.,'P3':5.623}[name])
        fp = homogeneous_fixed_point(p)
        for r in g.itertuples():
            e = plant_entries(r.mu, fp, p)
            rate, omega = leading(np.linalg.eigvals(chain_blocks(e, r.m1, int(r.n))))
            err.append(max(abs(float(rate)-r.rate), abs(float(omega)-r.omega), abs(float(dc_gain(e))-r.G), abs(float(peak_gain(e)[0][0])-r.hinf)))
    result['finite_operating_rows_checked'] = len(err)
    result['max_operating_error'] = max(err)
    frames, pole_errors, gain_errors = [], [], []
    for design, seed, df in designs():
        saved = pd.read_csv(data/f'pathway_resolution/sample_{design}_{seed}.csv.gz')
        frames.append(saved)
        # Fixed evenly spaced sample; no selection by outcome.
        idx = np.linspace(0,len(df)-1,16,dtype=int)
        for k in idx:
            p = NotchDeltaParams(**{key:float(df.iloc[k][key]) for key in NotchDeltaParams.__dataclass_fields__})
            fp = homogeneous_fixed_point(p)
            e = plant_entries(MUS, fp, p)
            active = classify(dc_gain(e), peak_gain(e)[0]) != 'II'
            gain_errors.append(abs(float(dc_gain(plant_entries(-3.,fp,p)))-saved.iloc[k].G_K))
            for n in (1,4,8,32):
                ev = np.linalg.eigvals(chain_blocks(e, 1/p.d_ASC, n))
                rates, omega = leading(ev, 1e-9)
                # Class-II poles were intentionally omitted in deposited sample outputs.
                if np.isfinite(saved.iloc[k][f'rate_n{n}']):
                    pole_errors.append(abs(float(rates[active].max())-saved.iloc[k][f'rate_n{n}']))
        print('checked',design,seed,flush=True)
    fresh = summarise(pd.concat(frames,ignore_index=True))
    old = pd.read_csv(data/'pathway_resolution/replicates.csv')
    cols = old.select_dtypes('number').columns
    delta = np.abs(fresh[cols].to_numpy()-old[cols].to_numpy())
    result.update(sample_rows_summarised=sum(map(len,frames)), sampled_parameter_vectors=16*len(frames),
        max_replicate_summary_error=float(np.nanmax(delta)), max_sampled_pole_error=max(pole_errors),
        max_sampled_gain_error=max(gain_errors))
    summary = json.loads((data/'espl_turnover_audit/summary.json').read_text())
    missing, wrong = [], []
    for name, digest in summary['inputs_sha256'].items():
        p = ROOT/name
        if not p.exists(): missing.append(name)
        elif hashlib.sha256(p.read_bytes()).hexdigest()!=digest: wrong.append(name)
    result['turnover_source_integrity'] = dict(checked=len(summary['inputs_sha256']),missing=missing,mismatched=wrong)
    result['excluded_incomplete_study'] = dict(lattice_expected=106,lattice_files=len(list((data/'pathway_lattice/cases').glob('*.npz'))),patch_expected=96,patch_files=len(list((data/'pathway_lattice/patch_cases').glob('*.npz'))),reason='Production log ends with BrokenProcessPool; no complete runs.csv or patch_runs.csv. Not used in the paper.')
    print(json.dumps(result,indent=2),flush=True)
    assert max(err)<1e-8 and max(pole_errors)<1e-7 and max(gain_errors)<1e-8
    assert np.nanmax(delta)<1e-10 and not missing and not wrong
    result['passed']=True
    (out/'numerical_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
