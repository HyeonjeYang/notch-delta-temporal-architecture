"""Check compatible initial responses for the exchanged-time linear models.

Disclosed algebraic followup to the joint-turnover audit. Matching poles alone
does not generally match responses to arbitrary biochemical initial conditions.
Here E(0)=A(0), S(0)=q(A(0)) supplies the compatible linear initial relation.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.linalg import expm
from model.equations import dhillS_dA
from model.fixed_point import homogeneous_fixed_point
from scripts.espl_comparison import parameters,kernel_hash
from scripts.espl_models import mode_block
from stability.mode_scan import UNIQUE_MU

OUT=ROOT/'figures/data/espl_turnover_audit'


def main():
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    protocol=dict(timing='disclosed algebraic followup; before matrix-exponential verification',
        points=['P2','P3'],time_pairs=[[10.,40.],[40.,10.]],modes='all54 distinct modes',
        times=[0.,.5,2.,10.,50.],delta_DNA=[.3,-.2,.1],
        compatible_initial='deltaE=deltaA; deltaS=qprime(Astar)*deltaA',
        outputs=['D','N','A','S'],scope='linearised output responses for the stated compatible initial relation, not arbitrary five-state perturbations',
        source_sha256=sha(__file__),original_kernel_sha256=kernel_hash(),
        joint_protocol_sha256=sha(OUT/'protocol.json'))
    path=OUT/'linear_initialisation_protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:raise RuntimeError('changed linear-initialisation check')
    path.write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    rows=[];arrays={};output=[0,1,2,4]
    for point in protocol['points']:
        p=parameters(point,10.);q=parameters(point,40.);fp=homogeneous_fixed_point(p)
        slope=p.lam_ASC/p.d_ASC*dhillS_dA(fp[2],p)
        v=np.array([.3,-.2,.1,.1,slope*.1])
        for mu in UNIQUE_MU:
            a=mode_block(mu,fp,p,'AES',40.);b=mode_block(mu,fp,q,'AES',10.)
            x=np.array([(expm(a*t)@v)[output] for t in protocol['times']])
            y=np.array([(expm(b*t)@v)[output] for t in protocol['times']])
            error=float(np.max(abs(x-y)/np.maximum(1.,abs(x))))
            rows.append(dict(point=point,mu=mu,max_scaled_output_difference=error))
            arrays[f'{point}_{mu}_first']=x;arrays[f'{point}_{mu}_swapped']=y
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'linear_initialisation_checks.csv',index=False)
    np.savez_compressed(OUT/'linear_initialisation_outputs.npz',**arrays)
    result=dict(max_scaled_output_difference=float(frame.max_scaled_output_difference.max()),
                mode_pairs=len(frame),times_per_pair=5,protocol_sha256=sha(path),
                original_kernel_sha256=kernel_hash())
    assert result['max_scaled_output_difference']<1e-10
    (OUT/'linear_initialisation_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
