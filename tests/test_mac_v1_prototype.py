"""#319 V-1: the fixed-MAC prototype (prototypes/mac_v1, outside the library) - the properties the controls rely on."""

import numpy as np
import pytest

from prototypes.mac_v1.flows import Flow
from prototypes.mac_v1.mac import Grid, Integrator, StageSolver


def _rand(g, seed=0):
    rng = np.random.default_rng(seed)
    u, v = g.zeros()
    u[...] = rng.standard_normal(u.shape)
    v[...] = rng.standard_normal(v.shape)
    if not g.periodic:
        u[0], u[-1], v[:, 0], v[:, -1] = 0, 0, 0, 0
    return u, v


def _walls0(g, a, b):
    if not g.periodic:
        a[0], a[-1], b[:, 0], b[:, -1] = 0, 0, 0, 0
    return a, b


@pytest.mark.parametrize("periodic", [True, False])
def test_exact_solves_and_adjoint(periodic):
    g = Grid(16, periodic)
    u, v = _rand(g)
    xu, xv = g.helmholtz(u, v, 3.0, 0.7)
    lu, lv = g.lap(xu, xv)
    ru, rv = _walls0(g, 3.0 * xu - 0.7 * lu - u, 3.0 * xv - 0.7 * lv - v)
    assert max(np.abs(ru).max(), np.abs(rv).max()) < 1e-11
    pu, pv, _ = g.project(u, v)
    assert g.h * np.abs(g.div(pu, pv)).max() < 1e-12
    q = np.random.default_rng(1).standard_normal((16, 16))
    gu, gv = g.grad(q)
    assert abs((q * g.div(u, v)).sum() + (gu * u).sum() + (gv * v).sum()) < 1e-10      # D = -G^T


@pytest.mark.parametrize("periodic", [True, False])
def test_stage_solve_meets_both_equations(periodic):
    g = Grid(16, periodic)
    u, v = _rand(g, 2)
    S = StageSolver(g, 0.05, 1e-13)
    fu, fv = g.zeros()
    U, V, P = S.solve(u, v, fu, fv, 0.01)
    assert g.h * np.abs(g.div(U, V)).max() <= 1e-13
    lu, lv = g.lap(U, V)
    gu, gv = g.grad(P)
    ru, rv = _walls0(g, (U - u) / 0.01 - 0.05 * lu + gu, (V - v) / 0.01 - 0.05 * lv + gv)
    assert max(np.abs(ru).max(), np.abs(rv).max()) < 1e-9
    if periodic:
        assert S.iterations == [1]                     # Cahouet-Chabard is exact for the periodic case


def test_transport_free_stream_and_momentum():
    g = Grid(16, True)
    u, v = g.zeros()
    au, av = g.advect(u + 1.0, v + 0.37)
    assert np.abs(au).max() == 0.0 and np.abs(av).max() == 0.0
    fl = Flow("mix", g, 0.05)
    u, v = fl.velocity(0.3)
    au, av = g.advect(u, v)
    assert abs(au.sum()) < 1e-12 and abs(av.sum()) < 1e-12


def test_flows_are_discretely_divergence_free():
    for name, per in (("mix", True), ("box", False)):
        g = Grid(16, per)
        u, v = Flow(name, g, 0.05).velocity(0.4)
        assert g.h * np.abs(g.div(u, v)).max() < 1e-13


def _diffs(name, scheme, dts, T=0.25, n=16, **kw):
    g = Grid(n, name == "mix")
    fl = Flow(name, g, 0.05)
    out = []
    for dt in dts:
        I = Integrator(g, 0.05, fl.force, scheme=scheme, tol=1e-12 * fl.speed_ref(), **kw)
        u, v = fl.velocity(0.0)
        for s in range(int(round(T / dt))):
            u, v = I.step(u, v, s * dt, dt)
        out.append((u, v))
    d = [max(np.abs(out[k][0] - out[k + 1][0]).max(), np.abs(out[k][1] - out[k + 1][1]).max()) for k in range(len(out) - 1)]
    return [d[k] / d[k + 1] for k in range(len(d) - 1)]


def test_time_orders_of_the_switches():
    dts = (1 / 64, 1 / 128, 1 / 256)
    assert 3.3 <= _diffs("box", "sdirk2", dts)[0] <= 4.7
    assert 1.7 <= _diffs("box", "be", dts)[0] <= 2.5
    assert 3.3 <= _diffs("box", "sdirk2", dts, advect=False)[0] <= 4.7
    assert _diffs("box", "sdirk2", dts, advect=False, split=True)[0] <= 2.5      # K4: the wall splitting error
    fine = (1 / 128, 1 / 256, 1 / 512)                                           # explicit: past the pre-asymptotic dt
    assert 3.3 <= _diffs("mix", "heun", fine)[0] <= 4.7
    assert 1.7 <= _diffs("mix", "euler", fine)[0] <= 2.5


@pytest.mark.parametrize("power,want", [(2, "予測の内"), (1, "止める")])
def test_reader_on_synthetic_fields(monkeypatch, power, want):
    """The reading wiring (controls.verdicts) on fields with a known time error e = dt^power * s(x)."""
    from prototypes.mac_v1 import controls as K

    def fake_load(k, t):
        parts = dict(p.split("=") for p in k.split("|") if "=" in p)
        n, dt = int(parts["n"]), 1.0 / float(parts["dt"].split("/")[1])
        g = Grid(n, True)
        (xu, yu), (xv, yv) = g.face_positions()
        floor = "K5" in k
        e = dt ** power * (1.0 + 0.5 * np.sin(2 * np.pi * xu) * np.cos(2 * np.pi * yu))
        return (e + (1e-16 if floor else 0.0), dt ** power * np.cos(2 * np.pi * xv) + (1e-16 if floor else 0.0))

    monkeypatch.setattr(K, "load", fake_load)
    rows = K.verdicts("K1a", "C", 0.01, ("K1a", "K5a"), K._reading_module())
    assert rows and all(r["verdict"] == want for r in rows), {r["verdict"] for r in rows}
