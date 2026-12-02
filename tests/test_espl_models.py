"""Independent derivatives, equilibrium matching and memory-location controls."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from model.params import P0
from model.fixed_point import homogeneous_fixed_point
from model.equations import hill_ASC, dhillS_dA
from scripts.reviewer_models import adjacency
from scripts.cluster_selection import patch, SIDE, rhs as old_rhs
from scripts.espl_models import (NVAR, initial_state, unpack, rhs, jacobian,
                                 mode_block, loop, blocked_E, integrate)


@pytest.mark.parametrize("model", list(NVAR))
@pytest.mark.parametrize("eta", [0., 1.])
def test_spatial_jacobian_against_directional_difference(model, eta):
    p = replace(P0, lam_N=2.); fp = homogeneous_fixed_point(p)
    W = adjacency((5, 6)); m = np.linspace(.02, 1.5, 30)
    rng = np.random.default_rng(7421)
    state = initial_state(fp[:3, None]*(1+.2*rng.uniform(-1, 1, (3, 30))), p, m, model)
    if model in ("AES", "AE"): state[3] *= 1.2
    y = state.ravel(); v = rng.normal(size=y.size)*y; h = 1e-5
    fd = (rhs(0, y+h*v, p, W, m, model, 3., eta)-rhs(0, y-h*v, p, W, m, model, 3., eta))/(2*h)
    np.testing.assert_allclose(jacobian(y, p, W, m, model, 3., eta)@v, fd, rtol=2e-6, atol=2e-8)


@pytest.mark.parametrize("model", list(NVAR))
def test_matched_arbitrary_spatial_static_elimination(model):
    p = replace(P0, lam_N=2.); fp = homogeneous_fixed_point(p)
    ids, m, _ = patch(7, .5); W = adjacency((SIDE, SIDE)); c = SIDE*SIDE
    x = fp[:3, None]*(1+.1*np.random.default_rng(94).uniform(-1, 1, (3, c)))
    y = initial_state(x, p, m, model)
    f = rhs(0, y.ravel(), p, W, m, model, 10.).reshape(NVAR[model], c)
    target = old_rhs(0, x.ravel(), p, W, m, "DNA")
    np.testing.assert_allclose(f[:3].ravel(), target, atol=2e-14)
    np.testing.assert_allclose(f[3:], 0., atol=2e-15)
    J = jacobian(y.ravel(), p, W, m, model, 10.).toarray()
    R = J[:3*c, :3*c]
    if NVAR[model] > 3:
        R = R-J[:3*c, 3*c:]@np.linalg.solve(J[3*c:, 3*c:], J[3*c:, :3*c])
    expected = jacobian(x.ravel(), p, W, m, "DNA").toarray()
    np.testing.assert_allclose(R, expected, atol=2e-13)


def test_E_only_and_ASC_only_equal_time_constant_are_similar():
    for lam in (1., 2., 5.623):
        p = replace(P0, lam_N=lam); fp = homogeneous_fixed_point(p)
        # Locally S = Sq'(A*) E, with a negative but nonsingular derivative.
        qprime = p.lam_ASC/p.d_ASC*dhillS_dA(fp[2], p)
        T = np.diag([1., 1., 1., 1/qprime])
        for mu in (-3., -1., 0., 6.):
            AS = mode_block(mu, fp, p, "AS")
            AE = mode_block(mu, fp, p, "AE", 1/p.d_ASC)
            np.testing.assert_allclose(AE, T@AS@np.linalg.inv(T), atol=3e-13)
            np.testing.assert_allclose(loop(1j*np.logspace(-3, 2, 20), mu, fp, p, "AS"),
                                       loop(1j*np.logspace(-3, 2, 20), mu, fp, p, "AE", 1/p.d_ASC), atol=1e-14)


@pytest.mark.parametrize("model,tau", [("AES", .1), ("AES", 10.), ("AE", 10.)])
def test_plane_wave_block_matches_full_network(model, tau):
    from geometry.graph_spectrum import circulant_eigenvalue
    p = replace(P0, lam_N=2.); fp = homogeneous_fixed_point(p)
    r, c = np.indices((6, 9)); wave = np.exp(2j*np.pi*(2*r/6+4*c/9)).ravel()
    q = np.arange(1, NVAR[model]+1)*.2
    y = initial_state(np.broadcast_to(fp[:3, None], (3, 54)), p, np.ones(54), model)
    result = jacobian(y.ravel(), p, adjacency((6, 9)), np.ones(54), model, tau)@np.outer(q, wave).ravel()
    expected = np.outer(mode_block(circulant_eigenvalue(2, 4, 6, 9), fp, p, model, tau)@q, wave).ravel()
    np.testing.assert_allclose(result, expected, atol=2e-13)


@pytest.mark.parametrize("tau", [1., 1.0000000000001, 10., 40.])
def test_exact_blocked_mediator_against_independent_ODE(tau):
    t = np.linspace(0, 20, 101)
    sol = solve_ivp(lambda t, x: [-x[0], (x[0]-x[1])/tau], (0, 20), [.3, .7],
                    method="DOP853", rtol=1e-12, atol=1e-14, t_eval=t)
    np.testing.assert_allclose(blocked_E(t, .3, .7, 1., tau), sol.y[1], atol=2e-12)
    assert np.all(blocked_E(t, .3, .7, 1., tau) > 0)


def test_fast_mediator_recovers_original_nonstationary_trajectory():
    p = replace(P0, lam_N=2.); fp = homogeneous_fixed_point(p)
    W = adjacency((3, 3)); m = np.linspace(.2, 1.5, 9)
    x = np.broadcast_to(fp[:3, None], (3, 9))
    y4 = initial_state(x, p, m, "AS"); y5 = initial_state(x, p, m, "AES")
    f4, _, _ = integrate(y4, p, W, m, "AS", end=2.)
    errors = []
    for tau in (.01, .001):
        f5, _, _ = integrate(y5, p, W, m, "AES", tau, end=2.)
        errors.append(np.linalg.norm(f5[:, [0, 1, 2, 4]]-f4))
    assert errors[1] < .12*errors[0]


def test_AS_AE_similarity_also_holds_at_heterogeneous_common_equilibria():
    # The Jacobian identity holds on E=A,S=Sq(A), even before requiring the
    # remaining three equations to vanish; hence it applies to every equilibrium.
    p = replace(P0, lam_N=2.); fp = homogeneous_fixed_point(p)
    W = adjacency((5, 6)); m = np.linspace(.02, 3., 30)
    x = fp[:3, None]*(1+.5*np.random.default_rng(884).uniform(-1, 1, (3, 30)))
    AS = initial_state(x, p, m, "AS"); AE = initial_state(x, p, m, "AE")
    a = jacobian(AS.ravel(), p, W, m, "AS").toarray()
    b = jacobian(AE.ravel(), p, W, m, "AE", 1/p.d_ASC).toarray()
    qprime = m*p.lam_ASC/p.d_ASC*np.array([dhillS_dA(v, p) for v in x[2]])
    scale = np.r_[np.ones(90), 1/qprime]
    np.testing.assert_allclose(b, scale[:, None]*a/scale[None, :], atol=2e-13)
