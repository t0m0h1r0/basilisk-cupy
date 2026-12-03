"""#514 11.4 (a-1): the merged carried value MA on path (i). C's point 3: the reduction (centre off, the C-dependent
form, the start sets only) is the current K-A bit for bit; the merged form keeps a uniform flow and the total momentum;
the weights are within [0, 1] and are the start sets' 0/1 when m_w = 1; the hook leaves path (i)'s K-A unchanged."""

import numpy as np
import pytest

from prototypes.mac_v2.tp import TwoPhaseGrid
from prototypes.mac_v3.ma import TransportMA, merged_transport, weights
from prototypes.mac_v3.transport3 import Transport3
from prototypes.mac_v3.y0 import initial_fraction

N = 32


def state(seed=0, ratio=1e-3, shape="drop"):
    g = TwoPhaseGrid(N, "periodic", rho=(1.0, ratio), mu=(0.0, 0.0))
    rng = np.random.default_rng(seed)
    f = initial_fraction(N, shape)
    u = 1.0 + 0.1 * rng.standard_normal((N, N))
    v = 0.37 + 0.1 * rng.standard_normal((N, N))
    return g, f, u, v


@pytest.mark.parametrize("shape", ["drop", (1, 2)])
def test_reduction_is_the_current_ka_bit_for_bit(shape):
    g, f, u, v = state(shape=shape)
    for k in range(3):                                        # both sweep orders
        a, b = Transport3(g, carry="KA"), TransportMA(g, m_w=1, centre=False, cform="KA")
        a.order = b.order = k
        ra, rb = a.step(f, u, v, u, v, 0.25 / N), b.step(f, u, v, u, v, 0.25 / N)
        assert all(np.array_equal(x, y) for x, y in zip(ra, rb))


def test_merged_form_changes_the_result():
    g, f, u, v = state()
    ra = Transport3(g, carry="KA").step(f, u, v, u, v, 0.25 / N)
    rb = TransportMA(g, m_w=8).step(f, u, v, u, v, 0.25 / N)
    assert np.array_equal(ra[0], rb[0])                        # C's point 2 (b): f^{n+1} is the one transport's
    assert max(np.abs(ra[1] - rb[1]).max(), np.abs(ra[2] - rb[2]).max()) > 1e-8


def test_uniform_flow_and_momentum():
    g, f, _, _ = state()
    U = (1.0, 0.37)
    u, v = np.full((N, N), U[0]), np.full((N, N), U[1])
    _, u2, v2 = TransportMA(g, m_w=8).step(f, u, v, u, v, 0.25 / N)
    assert max(np.abs(u2 - U[0]).max(), np.abs(v2 - U[1]).max()) <= 1e-12
    g, f, u, v = state(seed=3)
    mu0, mv0 = g.face_mass(f)
    T = TransportMA(g, m_w=8)
    f2, u2, v2 = T.step(f, u, v, np.full((N, N), 1.0), np.full((N, N), 0.37), 0.25 / N)
    mu2, mv2 = g.face_mass(f2)
    P0 = np.array([(mu0 * u).sum(), (mv0 * v).sum()])
    P2 = np.array([(mu2 * u2).sum(), (mv2 * v2).sum()])
    ref = Transport3(g, carry="KA").step(f, u, v, np.full((N, N), 1.0), np.full((N, N), 0.37), 0.25 / N)
    P2ka = np.array([(mu2 * ref[1]).sum(), (mv2 * ref[2]).sum()])
    assert np.abs(P2 - P0).max() <= max(10 * np.abs(P2ka - P0).max(), 1e-13 * np.abs(P0).max())


def test_weights():
    g, f, u, v = state()
    T = TransportMA(g, m_w=8)
    sets = T._sets(f, u, v, 0.25 / N)
    w = weights([s[0] for s in sets], np.ones((N, N)), True, "centre")
    assert w.min() >= 0.0 and w.max() <= 1.0 and len(sets) == 8
    w1 = weights([sets[0][0]], np.ones((N, N)), True, "centre")
    assert set(np.unique(w1)) <= {0.0, 1.0}


def test_context_builds_the_merged_transport():
    from prototypes.mac_v3.s1v3 import S1V3
    g, f, u, v = state()
    with merged_transport(m_w=4):
        I = S1V3(g, tol=1e-10, uref=1.0)
    assert type(I.T).__name__ == "TransportMA" and I.T.m_w == 4
    assert type(S1V3(g, tol=1e-10, uref=1.0).T).__name__ == "Transport3"
