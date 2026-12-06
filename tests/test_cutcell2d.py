"""prototypes/cutcell2d: the cut-cell form with per-phase sub-cells (D's #518 74) -- mesh invariants, the exact
solution's interface conditions, the tool rows Z-1..Z-8 at small N, the words at their edges; mutants."""

from __future__ import annotations

import math
import types

import numpy as np
import pytest

from prototypes.cutcell2d import model as Mo
from prototypes.cutcell2d import stage1 as S


def check_mesh():
    for cfg in S.CONFIGS:
        m = Mo.Mesh(16, S.geo(cfg, 0.25, 10.0))
        D, M = m.operators(dense=True)
        assert abs(m.volumes().sum() - 1) < 1e-13
        assert set(np.abs(D).sum(axis=0).astype(int)) == {2} and S.conservation(D) == 0.0
        assert np.abs(M - M.T).max() < 1e-15 and np.linalg.eigvalsh(M)[0] > 0
        assert sum(c["cut"] for c in m.cells) > 0
    sq = [c for c in Mo.Mesh(8, S.geo((1, 2), 0.25, 10.0)).cells if not c["cut"]][0]
    MP = Mo.Mesh(8, S.geo((1, 2), 0.25, 10.0)).M_P(sq)[0]
    assert np.allclose(MP, np.eye(4) / (2 * sq["beta"]), atol=1e-15)        # the uncut square: the 2-point flux


def check_tolerance_large_grid():
    """The edge classification at N = 400 (h = 2.5e-3): a too tight tolerance split the faces (fixed)."""
    Mo.Mesh(400, S.geo((1, 2), 0.25, 10.0))                                    # raises if a DOF is not shared by 2


def check_exact():
    for r in (10.0, 1e-3):
        g = S.geo((1, 2), 0.375, r)
        ex = Mo.Exact(g)
        for xi in (g.xi0, g.xi1, 1 + g.xi0):
            e = 1e-9
            slope = (1 + abs(ex.c0)) / min(1.0, r)                    # max |V'| = max |W| / min beta
            assert abs(ex.V(xi - e) - ex.V(xi + e)) < 4 * e * slope
            bl, br = g.beta(xi - e), g.beta(xi + e)
            dl = (ex.V(xi - e) - ex.V(xi - 2 * e)) / e * bl
            dr = (ex.V(xi + 2 * e) - ex.V(xi + e)) / e * br
            assert abs(dl - dr) < 1e-5 * max(1.0, abs(dl))
        assert abs(ex.V(0.0) - ex.V(1.0)) < 1e-13 and abs(ex.V(0.3) - ex.V(2.3)) < 1e-14 * slope


def check_flux():
    """Exact.flux = beta grad u (central differences away from the interfaces), both slopes and both ratio sides."""
    for cfg in S.CONFIGS:
        for r in (10.0, 1e-3):
            g = S.geo(cfg, 0.25, r)
            ex = Mo.Exact(g)
            rng = np.random.default_rng(1)
            for _ in range(20):
                x, y = rng.random(2)
                if g.dist(x, y) < 0.02:
                    continue
                d = 1e-6
                gx = (ex.u(x + d, y) - ex.u(x - d, y)) / (2 * d)
                gy = (ex.u(x, y + d) - ex.u(x, y - d)) / (2 * d)
                b = g.beta(g.psi(x, y))
                fx, fy = ex.flux(np.array(x), np.array(y), b)
                sc = 1 + abs(b * gx) + abs(b * gy)
                assert abs(fx - b * gx) < 1e-6 * sc and abs(fy - b * gy) < 1e-6 * sc, (cfg, r, x, y)


def test_flux():
    check_flux()


def check_tools():
    assert S.z2()["ok"] and S.z4()["ok"] and S.z5()["ok"] and S.z6()["ok"]
    t8 = S.z8()
    assert t8["ok"] and t8["dims"] == {"form": 1, "no_interface_flux": 2, "wall_value": 0}
    t1 = S.z1(n=16)
    assert t1["ok"]
    assert S._pl_residual(16, 1, 2, 1.37, 10.0, 1.0) < 1e-12
    st = S.structure((1, 2), 0.25, 1e3, n=16)
    assert S.h123([st]) == {"H1": "当たり", "H2": "当たり", "H3": "当たり"}


def _case(order=2.0, under=False, flux_e=1.2, flux_i=2.0):
    rows = {}
    for reg in ("際セル", "近傍", "全", "内部"):
        for nm in ("Linf", "L2v13"):
            rows["Q1|%s|%s" % (reg, nm)] = {"order": [order, order], "under_floor": under if nm == "Linf" else None}
    rows["flux|際|Linf"] = {"order": [flux_e, flux_e], "under_floor": False}
    rows["flux|内部|Linf"] = {"order": [flux_i, flux_i], "under_floor": False}
    return {"rows": rows}


def check_words():
    cases = {k: _case() for k in range(4)}
    assert S.word_h4(cases) == "当たり" and S.word_h5(cases) == "当たり"
    cases[2]["rows"]["Q1|近傍|L2v13"]["order"] = [1.79, 2.0]
    assert S.word_h4(cases) == "外れ"
    cases = {k: _case() for k in range(4)}
    cases[1]["rows"]["Q1|際セル|Linf"]["under_floor"] = True
    assert S.word_h4(cases) == "読めない（床）"
    c = _case()
    del c["rows"]["Q1|際セル|L2v13"]
    assert S.word_h4({0: c}) == "読めない（欠け）"
    c = _case()
    del c["rows"]["flux|際|Linf"]
    assert S.word_h5({0: c}) == "読めない（欠け）"
    assert S.word_h5({0: _case(flux_e=0.99)}) == "外れ" and S.word_h5({0: _case(flux_i=1.79)}) == "外れ"
    assert S.word_h5({0: _case(flux_e=1.0, flux_i=1.8)}) == "当たり"
    b, a = _case(), _case()
    a["rows"]["Q1|全|Linf"]["order"] = [2.11, 2.0]
    assert S.word_h9(b, a)[1] == "外れ"
    a["rows"]["Q1|全|Linf"]["order"] = [2.09, 2.0]
    assert S.word_h9(b, a)[1] == "当たり"
    good = {"sym": 0.0, "min_eig": 0.0, "null": 1, "colsum": 0.0, "momentum": 0.0,
            "projection": {"momentum": 0.0, "energy_up": 0.0}, "step_pow": 1.0}
    assert S.h123([good]) == {"H1": "当たり", "H2": "当たり", "H3": "当たり"}
    for k, v, h in (("sym", 2e-12, "H1"), ("null", 2, "H1"), ("colsum", 1.0, "H2"), ("momentum", 2e-12, "H2"),
                    ("step_pow", 1 + 2e-10, "H3")):
        assert S.h123([dict(good, **{k: v})])[h] == "外れ", k
    assert S.under_floor(9.9e-14, 1e-14) and not S.under_floor(1.01e-13, 1e-14)
    assert S.floor_of({"res": 0, ("Q1", "全"): (1.0, 0)}, [{("Q1", "全"): (1.0 + 3e-15, 0)}])[("Q1", "全")] == pytest.approx(3e-15)


def check_empty_region():
    """No cut cell (the lines on grid lines): the cut-cell rows are None (not read), not a crash."""
    e = S.errors_one_grid(32, (1, 0), 0.5, 10.0)
    assert e[("Q1", "際セル")] == (None, None) and e[("flux", "際")][0] is None and e[("Q1", "全")][0] is not None


def test_empty_region():
    check_empty_region()


def check_interior_mean():
    """v1.4: the error's constant by the interior mean: a constant shift of phi changes no error."""
    g = S.geo((1, 2), 0.25, 10.0)
    m = Mo.Mesh(16, g)
    ex = Mo.Exact(g)
    F, f = Mo.exact_fluxes(m, ex)
    phi, Fh, res = Mo.solve(m, f, ex)
    e1 = S._errs(m, g, ex, F, phi, Fh, res)
    e2 = S._errs(m, g, ex, F, phi + 0.37, Fh, res)
    assert all(abs(e1[k][0] - e2[k][0]) < 1e-14 for k in e1 if k != "res")
    xc = m.centroids()
    cut = np.array([c["cut"] for c in m.cells])
    e3 = S._errs(m, g, ex, F, ex.u(xc[:, 0], xc[:, 1]) + 1e-3 * cut, Fh, res)   # an error on the cut cells only
    assert e3[("Q1", "内部")][0] == 0.0 and e3[("Q1", "際セル")][0] > 0


def test_mesh():
    check_mesh()


def test_tolerance_large_grid():
    check_tolerance_large_grid()


def test_exact():
    check_exact()


def test_tools():
    check_tools()


def test_words():
    check_words()


def test_interior_mean():
    check_interior_mean()


def test_sparse_dense():
    pytest.importorskip("scipy")
    assert S.z_sparse_dense()["ok"]


def test_pred_fields():
    assert all(set(v) == {"D", "A"} for v in S.PRED.values()) and "86e1c14" in S.PRED_SOURCE
    assert set(S.PRED) == {"H1", "H2", "H3", "H4", "H5", "H6", "H7a", "H7b", "H7c", "H7d", "H8", "H9", "H10"}


def test_stops_until_spec():
    if S.SPEC_2D_FIXED:
        pytest.skip("the 2-D spec is fixed")
    import json
    import os
    import tempfile
    fd, p = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        assert S.main([p]) == 1
        assert json.load(open(p, encoding="utf-8"))["problem"].startswith("スカラーの拡散")
    finally:
        os.remove(p)


MUTANTS = [
    (Mo, "uncut gamma", "        return (self.gfac if (c[\"cut\"] or self.gfac_all) else 1.0) / (2.0 * c[\"beta\"])",
     "        return (self.gfac if (c[\"cut\"] or self.gfac_all) else 1.0) / (1.0 * c[\"beta\"])"),
    (Mo, "consistency part beta", "        return (R @ R.T) / (c[\"beta\"] * c[\"area\"])", "        return (R @ R.T) / (c[\"area\"])"),
    (Mo, "projector dropped", "+ self.gamma(c) * (np.eye(len(E)) - Pn), N, R", "+ self.gamma(c) * np.eye(len(E)), N, R"),
    (Mo, "tolerance", "EDGE_TOL = 1e-9 ", "EDGE_TOL = 1e-14 "),
    (Mo, "interface sign", "                s = 1.0 if nu[0] * ov[0] + nu[1] * ov[1] > 0 else -1.0",
     "                s = 1.0"),
    (Mo, "phase from frac", "        return self.xi0 < f < self.xi1", "        return self.xi0 < s < self.xi1"),
    (Mo, "flux beta on tangent", "        fx = W * cw * g.p - 2 * np.pi * beta * self.V(s) * sw * (-g.q)",
     "        fx = W * cw * g.p - 2 * np.pi * self.V(s) * sw * (-g.q)"),
    (S, "interior mean", "    e = e - e[inner].mean()", "    e = e - e.mean()"),
    (S, "floor factor", "    return bool(err < 10 * fl)", "    return bool(err < 1 * fl)"),
    (S, "H4 floor ignored", "    if any(x[\"under_floor\"] for x in sel):", "    if False:"),
    (S, "H4 L2 skipped", "           for nm in (\"Linf\", \"L2v13\")]\n    if any(x is None for x in sel):",
     "           for nm in (\"Linf\",)]\n    if any(x is None for x in sel):"),
    (S, "H5 edge line", "all(v >= 1.0 for x in e for v in x[\"order\"])", "all(v >= 0.9 for x in e for v in x[\"order\"])"),
    (S, "H5 interior line", "all(v >= 1.8 for x in i for v in x[\"order\"])", "all(v >= 1.7 for x in i for v in x[\"order\"])"),
    (S, "H9 tol", "def word_h9(base, alt, tol=0.1):", "def word_h9(base, alt, tol=0.2):"),
    (S, "H1 null", "and v[\"null\"] == 1 for v in rows)", "for v in rows)"),
    (S, "H3 line", "    h3 = all(v[\"step_pow\"] <= 1 + LINE_STAB", "    h3 = all(v[\"step_pow\"] <= 1 + 1e-8"),
    (S, "Z8 gamma0 all", "    m0 = Mo.Mesh(n, g, gfac=0.0, gfac_all=True)", "    m0 = Mo.Mesh(n, g, gfac=0.0)"),
    (S, "Z5 ruler", "    Db[5] *= 1.01", "    Db[5] *= 1.0"),
]


@pytest.mark.parametrize("mod,name,old,new", MUTANTS, ids=[m[1] for m in MUTANTS])
def test_mutants_fail(mod, name, old, new, monkeypatch):
    src = open(mod.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mut = types.ModuleType("mut_" + mod.__name__.split(".")[-1])
    mut.__file__ = mod.__file__
    exec(compile(src.replace(old, new), mut.__name__, "exec"), mut.__dict__)
    if mod is Mo:
        for k in ("Geo", "Mesh", "Exact", "exact_fluxes", "_edge_segments", "solve", "_solve_reduced", "K_dense",
                  "K_reference", "_clip", "_area_centroid"):
            monkeypatch.setattr(Mo, k, getattr(mut, k))
    else:
        for k in ("z1", "z2", "z4", "z5", "z6", "z8", "_pl_residual", "_errs", "read_case", "word_h4", "word_h5",
                  "word_h9", "h123", "structure", "floor_of", "geo", "under_floor"):
            monkeypatch.setattr(S, k, getattr(mut, k))
    failed = False
    for fn in (check_mesh, check_exact, check_flux, check_tools, check_words, check_interior_mean, check_tolerance_large_grid):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name
