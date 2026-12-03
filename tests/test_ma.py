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


# ---- E on #531 (important 1): an independent loop reference of the merged carried value, hand-made sets, _sets ------
from prototypes.mac_v3 import ma as MA  # noqa: E402


def ref_carry(q, masks, M, Phi, h, kind, m, Kd, q0, centre, cform):
    """Written apart from ma.py (no _idx / _take): periodic line along axis 0, one column at a time."""
    K, ncol = q.shape
    out = np.zeros(M.shape)

    def cells(k):
        if kind == "centre":                              # face k between control volumes k and k + 1
            L, R = k, (k + 1) % K
        else:                                             # face k between control volumes k - 1 and k
            L, R = (k - 1) % K, k
        return (L - 1) % K, L, R, (R + 1) % K

    def carried(qq, j):
        c = np.zeros(K)
        for k in range(K):
            LL, L, R, RR = cells(k)
            if M[k, j] > 0:
                G, D, U = L, R, LL
            else:
                G, D, U = R, L, RR
            w = np.mean([float(mk[U, j] and mk[G, j] and mk[D, j]) for mk in masks])
            a, b = qq[D] - qq[G], qq[G] - qq[U]
            if cform == "C0":
                dl = (2 * a + b) / 6
            else:
                C = abs(Phi[k, j]) / (h * h)
                dl = (1 - C) / 6 * ((2 - C) * a + (1 + C) * b)
            c[k] = qq[G] + w * dl
        return c

    for j in range(ncol):
        qq = q[:, j].copy()
        if centre:
            c0 = np.zeros(K)
            for k in range(K):
                LL, L, R, RR = cells(k)
                G, D, U = (L, R, LL) if M[k, j] > 0 else (R, L, RR)
                w = np.mean([float(mk[U, j] and mk[G, j] and mk[D, j]) for mk in masks])
                c0[k] = qq[G] + w * (2 * (qq[D] - qq[G]) + (qq[G] - qq[U])) / 6
            F = M[:, j] * c0
            if kind == "centre":
                dF, dM = F - np.roll(F, 1), M[:, j] - np.roll(M[:, j], 1)
            else:
                dF, dM = np.roll(F, -1) - F, np.roll(M[:, j], -1) - M[:, j]
            qq = (m[:, j] * qq - 0.5 * dF + 0.5 * Kd[:, j] * q0[:, j]) / (m[:, j] - 0.5 * dM + 0.5 * Kd[:, j])
        out[:, j] = carried(qq, j)
    return out


@pytest.mark.parametrize("kind", ["centre", "face"])
@pytest.mark.parametrize("centre,cform", [(True, "C0"), (False, "C0"), (False, "KA"), (True, "KA")])
def test_against_the_loop_reference(kind, centre, cform):
    rng = np.random.default_rng(11)
    K, ncol, h = 16, 5, 1.0 / 16
    q, q0 = rng.standard_normal((K, ncol)), rng.standard_normal((K, ncol))
    M = rng.standard_normal((K, ncol)) * 1e-3
    Phi = rng.standard_normal((K, ncol)) * 0.3 * h * h
    m = 1.0 + rng.random((K, ncol))
    Kd = 1e-3 * rng.standard_normal((K, ncol))
    masks = [rng.random((K, ncol)) > 0.3 for _ in range(5)]
    a = MA.carry_ma(q, masks, M, Phi, h, True, kind, m, Kd, q0, centre, cform)
    b = ref_carry(q, masks, M, Phi, h, kind, m, Kd, q0, centre, cform)
    assert np.allclose(a, b, rtol=1e-13, atol=1e-13), np.abs(a - b).max()


def test_hand_made_weights():
    K = 8
    one = np.ones((K, 1), bool)
    half = one.copy()
    half[4, 0] = False                                         # control volume 4 is a band volume in one of two sets
    M = np.ones((K, 1))                                        # all to +: face k carries from G = k (centre kind)
    w = MA.weights([one, half], M, True, "centre")
    # face k uses U = k-1, G = k, D = k+1: the faces touching volume 4 are k = 3, 4, 5 -> weight 1/2, the rest 1
    assert [float(x) for x in w[:, 0]] == [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0]
    assert [float(x) for x in MA.weights([half], M, True, "centre")[:, 0]] == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]


def test_sets_are_the_sub_steps():
    from prototypes.mac_v3.ka import cv_masks, uniform_cells
    g, f, u, v = state(shape=(1, 2))
    dt, mw = 0.25 / N, 4
    T = TransportMA(g, m_w=mw)
    sets = T._sets(f, u, v, dt)
    sub, fj, want = Transport3(g, carry="donor"), f, []
    for j in range(mw):
        want.append(cv_masks(uniform_cells(fj, g.rho1, g.rho2, True, True), True, True))
        fj, _, _ = sub.step(fj, 0 * u, 0 * v, u, v, dt / mw)
    assert len(sets) == mw and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(sets, want))
    assert not all(np.array_equal(sets[0][0], s[0]) for s in sets[1:])       # the sets do move inside the step
