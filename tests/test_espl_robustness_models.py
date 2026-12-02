"""Independent checks for the nonlinear induction used in the robustness study."""
from dataclasses import replace
import numpy as np
import pytest
from model.params import P0
from model.fixed_point import homogeneous_fixed_point
from model.equations import hill_ASC, dhillS_dA
from scripts.reviewer_models import adjacency
from scripts.espl_models import rhs as old_rhs, initial_state as old_initial
from scripts.espl_robustness_models import (encode, decode, induction_derivative,
    initial_state, rhs, jacobian, integrate, NVAR)


@pytest.mark.parametrize("exponent", [1., 2.])
def test_induction_inverse_preserves_entire_curve(exponent):
    A = np.geomspace(1e-5, 1e3, 100); K = .7
    np.testing.assert_allclose(decode(encode(A, "hill", K, exponent), "hill", K, exponent), A, rtol=2e-10)
    h = 1e-5
    fd = (encode(A*(1+h), "hill", K, exponent)-encode(A*(1-h), "hill", K, exponent))/(2*h*A)
    np.testing.assert_allclose(fd, induction_derivative(A, "hill", K, exponent), rtol=2e-5, atol=2e-11)


@pytest.mark.parametrize("model", ["AS", "AE", "AES", "DNA"])
def test_linear_wrapper_agrees_with_frozen_equations(model):
    p = replace(P0, lam_N=2.); fp = homogeneous_fixed_point(p)
    W = adjacency((3, 3)); m = np.linspace(.02, 1.5, 9)
    x = fp[:3, None]*np.ones((3, 9))
    y = initial_state(x, p, m, model)
    np.testing.assert_array_equal(y, old_initial(x, p, m, model))
    np.testing.assert_allclose(rhs(0, y.ravel(), p, W, m, model, 10.), old_rhs(0, y.ravel(), p, W, m, model, 10.), atol=1e-14)


@pytest.mark.parametrize("model", ["AE", "AES"])
@pytest.mark.parametrize("exponent", [1., 2.])
def test_nonlinear_spatial_jacobian_independently(model, exponent):
    p = replace(P0, lam_N=2.); fp = homogeneous_fixed_point(p)
    W = adjacency((3, 4)); m = np.linspace(.02, 3., 12); rng = np.random.default_rng(203)
    x = fp[:3, None]*(1+.2*rng.uniform(-1, 1, (3, 12)))
    y = initial_state(x, p, m, model, "hill", fp[2], exponent, E_factor=1.4).ravel()
    direction = rng.normal(size=y.size)*np.maximum(y, 1e-3); h = 1e-6
    args = (p, W, m, model, 10., "hill", fp[2], exponent)
    fd = (rhs(0, y+h*direction, *args)-rhs(0, y-h*direction, *args))/(2*h)
    np.testing.assert_allclose(jacobian(y, *args)@direction, fd, rtol=2e-6, atol=1e-8)


@pytest.mark.parametrize("exponent", [1., 2.])
def test_nonlinear_AE_and_AS_similarity_at_arbitrary_shared_state(exponent):
    p = replace(P0, lam_N=5.623); fp = homogeneous_fixed_point(p)
    W = adjacency((3, 4)); m = np.linspace(.02, 3., 12)
    x = fp[:3, None]*(1+.3*np.random.default_rng(38).uniform(-1, 1, (3, 12)))
    K = .5*fp[2]
    AS = initial_state(x, p, m, "AS")
    AE = initial_state(x, p, m, "AE", "hill", K, exponent)
    a = jacobian(AS.ravel(), p, W, m, "AS", 0.).toarray()
    b = jacobian(AE.ravel(), p, W, m, "AE", 1/p.d_ASC, "hill", K, exponent).toarray()
    qprime = m*p.lam_ASC/p.d_ASC*np.array([dhillS_dA(v, p) for v in x[2]])
    scale = np.r_[np.ones(36), induction_derivative(x[2], "hill", K, exponent)/qprime]
    np.testing.assert_allclose(b, scale[:, None]*a/scale[None, :], atol=3e-12)
    np.testing.assert_allclose(rhs(0, AE.ravel(), p, W, m, "AE", 10., "hill", K, exponent)[:36],
                               rhs(0, AS.ravel(), p, W, m, "AS", 0.)[:36], atol=3e-14)


def test_fast_saturating_mediator_converges_to_AS():
    p = replace(P0, lam_N=2.); fp = homogeneous_fixed_point(p)
    W = adjacency((3, 3)); m = np.linspace(.2, 1.5, 9); x = fp[:3, None]*np.ones((3, 9))
    y = initial_state(x, p, m, "AS")
    ref, _, _ = integrate(y, p, W, m, "AS", 0., end=2.)
    errors = []
    for tau in (.01, .001):
        y = initial_state(x, p, m, "AES", "hill", fp[2], 2.)
        f, _, _ = integrate(y, p, W, m, "AES", tau, "hill", fp[2], 2., end=2.)
        errors.append(np.linalg.norm(f[:, [0, 1, 2, 4]]-ref))
    assert errors[1] < .13*errors[0]
