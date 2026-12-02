"""Exact nonlinear realization, beyond equilibrium/local-linear equivalence."""
from dataclasses import replace
import numpy as np
import pytest
from model.params import P0
from scripts.reviewer_models import adjacency
from scripts.espl_robustness_models import rhs,unpack


@pytest.mark.parametrize('seed',[32,117,904])
def test_saturating_E_is_exact_ASC_realization_off_equilibrium(seed):
    rng=np.random.default_rng(seed);p=replace(P0,lam_N=5.623)
    W=adjacency((3,4));m=np.geomspace(.02,3.,12);C=m*p.lam_ASC/p.d_ASC
    x=np.exp(rng.uniform(-3,1,(3,12)));S=C*rng.uniform(.03,.97,12)
    AS=np.vstack([x,S]);AE=np.vstack([x,1-S/C])
    a=rhs(0,AS.ravel(),p,W,m,'AS',0.).reshape(4,-1)
    b=rhs(0,AE.ravel(),p,W,m,'AE',1/p.d_ASC,'hill',p.Kd,p.n_ASC).reshape(4,-1)
    np.testing.assert_allclose(b[:3],a[:3],rtol=3e-14,atol=5e-14)
    np.testing.assert_allclose(-C*b[3],a[3],rtol=3e-14,atol=5e-14)
    outputs=unpack(AE.ravel(),p,m,'AE','hill',p.Kd,p.n_ASC)
    np.testing.assert_allclose(outputs[4],S,rtol=3e-14,atol=5e-14)
