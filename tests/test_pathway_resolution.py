"""Resolved downstream pathways: matched loops, exact peak gain and the three classes."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from control.state_space import G_exact, nyquist_curve
from geometry.graph_spectrum import build_adjacency_matrix
from model.cascade import (PLACEMENTS, L0, chain_blocks, classify, delay_roots, dc_gain, erlang,
                           initial_state, jacobian, leading, peak_gain, plant_entries, rhs)
from model.fixed_point import homogeneous_fixed_point
from model.jacobian import jacobian_block
from model.params import P0, NotchDeltaParams
from scripts.espl_models import mode_block
from scripts.reviewer_models import adjacency

MUS = (-3.0, -1.5, 0.0, 2.0, 6.0)


def random_params(rng, count=25):
    names = list(NotchDeltaParams.__dataclass_fields__)
    out = []
    for _ in range(count):
        values = {k: float(np.exp(rng.uniform(np.log(.1), np.log(10)))*getattr(P0, k)) for k in names}
        values["n_d"], values["n_ASC"] = rng.uniform(1, 6, 2)
        out.append(NotchDeltaParams(**values))
    return out


@pytest.mark.parametrize("lam_N", [1.0, 2.0, 5.623])
def test_plant_entries_and_n1_chain_reproduce_jacobian_block(lam_N):
    p = replace(P0, lam_N=lam_N); fp = homogeneous_fixed_point(p)
    for mu in MUS:
        J = jacobian_block(mu, fp, p)
        e = plant_entries(mu, fp, p)
        np.testing.assert_allclose(chain_blocks(e, 1/p.d_ASC, 1), J, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(dc_gain(e), G_exact(J), rtol=1e-12)
        w = np.logspace(-3, 2, 40)
        np.testing.assert_allclose(L0(1j*w, e)/(1 + 1j*w/p.d_ASC), nyquist_curve(J, w), rtol=1e-11)


def test_n2_chain_equals_AES_with_equal_halves():
    p = replace(P0, lam_N=2.0); fp = homogeneous_fixed_point(p)
    for mu in MUS:
        e = plant_entries(mu, fp, p)
        # AES with tau_E = tau_S = 5 is a different realisation of the same two-stage loop.
        q = replace(p, lam_ASC=2*p.lam_ASC, d_ASC=2*p.d_ASC)
        aes = np.sort_complex(np.linalg.eigvals(mode_block(mu, fp, q, "AES", 5.0)))
        chain = np.sort_complex(np.linalg.eigvals(chain_blocks(e, 10.0, 2)))
        np.testing.assert_allclose(chain, aes, atol=1e-12)


def test_chain_loop_is_L0_times_erlang():
    p = replace(P0, lam_N=2.0); fp = homogeneous_fixed_point(p)
    for n in (1, 3, 8):
        for mu in MUS:
            e = plant_entries(mu, fp, p)
            J = chain_blocks(e, 10.0, n)
            for s in (0.3 + 0.2j, 1.1j, 0.05):
                char = np.linalg.det(s*np.eye(3 + n) - J)
                open_ = np.linalg.det(s*np.eye(3) - J[:3, :3])*(s + n/10.0)**n
                np.testing.assert_allclose(char/open_, 1 - L0(s, e)*erlang(s, 10.0, n), rtol=1e-9, atol=1e-12)


def test_peak_gain_matches_dense_frequency_grid():
    rng = np.random.default_rng(20261028)
    w = np.r_[0.0, np.geomspace(1e-7, 1e4, 200001)]
    for p in random_params(rng, 30):
        fp = homogeneous_fixed_point(p)
        for mu in (-3.0, -1.0, 0.0, 3.0, 6.0):
            e = plant_entries(mu, fp, p)
            exact, _ = peak_gain(e)
            grid = np.abs(L0(1j*w, e)).max()
            assert exact[0] >= grid*(1 - 1e-12)
            np.testing.assert_allclose(exact[0], grid, rtol=1e-7)


def test_vectorised_entries_match_scalar_entries():
    rng = np.random.default_rng(7)
    ps = random_params(rng, 6)
    fps = np.array([homogeneous_fixed_point(p) for p in ps]).T
    batch = {k: np.array([getattr(p, k) for p in ps]) for k in NotchDeltaParams.__dataclass_fields__}
    mus = np.array(MUS)
    e = plant_entries(mus[None, :], fps[:, :, None], {k: v[:, None] for k, v in batch.items()})
    for i, p in enumerate(ps):
        for j, mu in enumerate(mus):
            J = jacobian_block(mu, fps[:, i], p)
            np.testing.assert_allclose(chain_blocks({k: v[i, j] for k, v in e.items()}, 1/p.d_ASC, 1), J,
                                       rtol=1e-12, atol=1e-14)


def test_class_theorems_on_random_resolutions():
    """Class I is unstable and class II stable for arbitrary positive cascades."""
    rng = np.random.default_rng(31)
    checked = {"I": 0, "II": 0}
    for p in random_params(rng, 40):
        fp = homogeneous_fixed_point(p)
        for mu in (-3.0, -2.0, 0.0, 6.0):
            e = plant_entries(mu, fp, p)
            cls = classify(dc_gain(e), peak_gain(e)[0])[0]
            if cls == "III":
                continue
            for _ in range(3):
                n = int(rng.integers(1, 9)); taus = np.exp(rng.uniform(-3, 4, n))
                J = chain_blocks(e, 1.0, n)
                for k in range(n):  # heterogeneous stage rates, still unit DC gain
                    J[3 + k, 3 + k] = -1/taus[k]
                    J[3 + k, 2 + k] *= (1/taus[k])/(n/1.0)
                lead = np.linalg.eigvals(J).real.max()
                assert (lead > 0) if cls == "I" else (lead < 0)
                checked[cls] += 1
    assert min(checked.values()) > 20


def test_jensen_ordering_of_real_growth_in_erlang_family():
    p = replace(P0, lam_N=5.623); fp = homogeneous_fixed_point(p)
    e = plant_entries(-3.0, fp, p)
    rates = []
    for n in (1, 2, 4, 8, 16, 32):
        eig = np.linalg.eigvals(chain_blocks(e, 10.0, n))
        rates.append(max(z.real for z in eig if abs(z.imag) < 1e-9))
    assert np.all(np.diff(rates) < 0)
    real_delay = max(z.real for z in delay_roots(e, 10.0, [rates[-1]]) if abs(z.imag) < 1e-9)
    assert real_delay < rates[-1]


def test_delay_roots_match_long_erlang_limit():
    p = replace(P0, lam_N=2.0); fp = homogeneous_fixed_point(p)
    e = plant_entries(6.0, fp, p)
    eig = np.linalg.eigvals(chain_blocks(e, 10.0, 512))
    top = eig[np.argsort(-eig.real)[:6]]
    roots = delay_roots(e, 10.0, top)
    assert abs(roots[0] - top[np.argmax(top.real)]) < 2e-3


def test_delay_roots_keep_hidden_uniform_pole():
    """With d_D = d_N the uniform plant has an exact pole-zero cancellation at -d_D."""
    p = P0; fp = homogeneous_fixed_point(p)
    e = plant_entries(6.0, fp, p)
    roots = delay_roots(e, 10.0, [-0.5 + 0.25j])
    assert np.min(np.abs(roots + p.d_D)) < 1e-10
    assert abs(roots[0] + p.d_D) < 1e-10  # it is the rightmost root


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("n", [1, 2, 4])
def test_lattice_jacobian_and_shared_equilibrium(placement, n):
    p = replace(P0, lam_N=2.0); fp = homogeneous_fixed_point(p)
    W = adjacency((5, 6)); cells = 30
    m = np.linspace(.3, 1.4, cells)
    rng = np.random.default_rng(5)
    x = initial_state(fp[:3, None]*(1 + .2*rng.uniform(-1, 1, (3, cells))), p, m, n, placement)
    x[3:] *= 1 + .1*rng.uniform(-1, 1, x[3:].shape)
    y = x.ravel(); v = rng.normal(size=y.size)*y; h = 1e-6
    fd = (rhs(0, y + h*v, p, W, m, n, 7.0, placement) - rhs(0, y - h*v, p, W, m, n, 7.0, placement))/(2*h)
    np.testing.assert_allclose(jacobian(y, p, W, m, n, 7.0, placement)@v, fd, rtol=1e-6, atol=1e-8)
    # Homogeneous equilibrium is shared by every placement and depth.
    W6 = csr_matrix(build_adjacency_matrix(6, 6))
    y0 = initial_state(np.repeat(fp[:3, None], 36, 1), p, np.ones(36), n, placement).ravel()
    assert np.abs(rhs(0, y0, p, W6, np.ones(36), n, 7.0, placement)).max() < 1e-12


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_placements_share_the_linear_spectrum(placement):
    p = replace(P0, lam_N=2.0); fp = homogeneous_fixed_point(p)
    W = csr_matrix(build_adjacency_matrix(6, 6)); n = 3; cells = 36
    y0 = initial_state(np.repeat(fp[:3, None], cells, 1), p, np.ones(cells), n, placement).ravel()
    J = jacobian(y0, p, W, np.ones(cells), n, 10.0, placement).toarray()
    canon = lambda z: z[np.lexsort((np.abs(z.imag), np.round(z.real, 8)))]
    lattice = canon(np.linalg.eigvals(J))
    mus = np.linalg.eigvalsh(build_adjacency_matrix(6, 6))
    blocks = np.concatenate([np.linalg.eigvals(chain_blocks(plant_entries(mu, fp, p), 10.0, n)) for mu in mus])
    np.testing.assert_allclose(lattice.real, canon(blocks).real, atol=1e-9)
    np.testing.assert_allclose(np.abs(lattice.imag), np.abs(canon(blocks).imag), atol=1e-9)
