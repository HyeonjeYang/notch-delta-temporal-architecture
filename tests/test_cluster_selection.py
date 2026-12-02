"""Check operational readouts and the heterogeneous competence extension."""
import dataclasses
import numpy as np
import pytest
from model.params import P0
from model.fixed_point import homogeneous_fixed_point
from model.equations import hill_ASC
from scripts.reviewer_models import adjacency
from scripts.cluster_selection import SIDE,patch,rhs,jacobian,confirmation,molecular_states,readouts,integrate


@pytest.mark.parametrize("model",["full","DNA"])
@pytest.mark.parametrize("eta",[0.,1.])
def test_competence_jacobian_directional_difference(model,eta):
    p=dataclasses.replace(P0,lam_N=2.)
    fp=homogeneous_fixed_point(p);ids,m,_=patch(7,.5);W=adjacency((SIDE,SIDE))
    rng=np.random.default_rng(1234);fields=fp[:,None]*(1+.1*rng.uniform(-1,1,(4,SIDE*SIDE)))
    if model=="DNA":fields=fields[:3]
    v=rng.normal(size=fields.shape)*fields;h=1e-5;y=fields.ravel()
    fd=(rhs(0,y+h*v.ravel(),p,W,m,model,eta)-rhs(0,y-h*v.ravel(),p,W,m,model,eta))/(2*h)
    np.testing.assert_allclose(jacobian(y,p,W,m,model,eta)@v.ravel(),fd,rtol=2e-6,atol=2e-8)


def test_heterogeneous_qss_preserves_vector_field_and_static_schur():
    p=dataclasses.replace(P0,lam_N=2.)
    _,m,_=patch(5,2.);W=adjacency((SIDE,SIDE));c=SIDE*SIDE
    fp=homogeneous_fixed_point(p);rng=np.random.default_rng(456)
    x=fp[:3,None]*(1+.2*rng.uniform(-1,1,(3,c)));S=m*p.lam_ASC/p.d_ASC*hill_ASC(x[2],p)
    full=np.vstack([x,S]);f=rhs(0,full.ravel(),p,W,m,"full").reshape(4,c)
    np.testing.assert_allclose(f[:3].ravel(),rhs(0,x.ravel(),p,W,m,"DNA"),atol=2e-14)
    np.testing.assert_allclose(f[3],0,atol=1e-15)
    J=jacobian(full.ravel(),p,W,m,"full").toarray();R=J[:3*c,:3*c]+J[:3*c,3*c:]@J[3*c:,:3*c]/p.d_ASC
    np.testing.assert_allclose(R,jacobian(x.ravel(),p,W,m,"DNA").toarray(),atol=2e-13)


def test_confirmation_requires_same_identity_and_reports_confirmation_time():
    t=np.arange(9.)
    assert confirmation(t,[-1,0,0,0,0,1,1,1,1],3)==(4.,0,True)
    assert np.isnan(confirmation(t,[-1,0,0,1,1,0,0,1,1],3)[0])


def test_candidate_is_not_any_high_proneural_cell():
    p=P0
    identity,count,supp=molecular_states(np.array([[10.,.01,.01],[10.,10.,.01],[10.,.01,.01]]),
        np.array([[.01,10.,10.],[.01,.01,10.],[10.,10.,10.]]),p,.8)
    np.testing.assert_array_equal(identity,[0,-1,-1]);np.testing.assert_array_equal(count,[1,2,0])


def test_patch_does_not_remove_edges_or_mark_background_as_competent():
    ids,m,coords=patch(7,0.);W=adjacency((SIDE,SIDE))
    assert len(ids)==7 and len(set(ids))==7 and m[ids].min()==1.
    np.testing.assert_array_equal(np.asarray(W.sum(axis=1)).ravel(),6.)
    assert np.max(m[np.setdiff1d(np.arange(SIDE*SIDE),ids)])==.02


def test_deadline_does_not_count_an_unconfirmed_return_after_loss():
    p=P0;ids,m,_=patch(7,0.);t=np.arange(0,600.01,.5)
    fields=np.zeros((len(t),4,SIDE*SIDE));fields[:,2,:]=10.;fields[:,3,:]=.01
    good=(t<=15)|(t>=25)
    fields[good,2,ids[0]]=.01;fields[good,3,ids[0]]=10.
    rows,_,_=readouts(t,fields,ids,m,p,"full")
    result=next(r for r in rows if r['high']==.8 and r['dwell']==10.)
    assert result['confirmation_time']==10.
    assert result['later_loss']
    assert not result['confirmed_by_25']
    assert result['confirmed_by_50']


@pytest.mark.parametrize("model",["full","DNA"])
def test_blocked_NICD_follows_exact_positive_decay_below_atol(model):
    p=dataclasses.replace(P0,lam_N=2.)
    fp=homogeneous_fixed_point(dataclasses.replace(p,lam_ASC=.02*p.lam_ASC))
    ids,m,_=patch(7,0.);W=adjacency((SIDE,SIDE));ns=4 if model=="full" else 3
    x=np.broadcast_to(fp[:,None],(4,SIDE*SIDE)).copy();x[3]=m*p.lam_ASC/p.d_ASC*hill_ASC(x[2],p)
    fields,times=integrate(x[:ns],p,W,m,model,0.,end=100.)
    expected=x[2,None,:]*np.exp(-p.d_A*times[:,None])
    np.testing.assert_allclose(fields[:,2],expected,rtol=2e-15,atol=0)
    assert fields.min()>0
    restored,_=integrate(fields[-1],p,W,m,model,1.,end=1.)
    np.testing.assert_array_equal(restored[0],fields[-1])
    assert restored.min()>0
