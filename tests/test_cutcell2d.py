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
    assert S.word_h5({0: _case(flux_e=0.79)}) == "外れ" and S.word_h5({0: _case(flux_i=1.79)}) == "外れ"
    assert S.word_h5({0: _case(flux_e=0.8, flux_i=1.8)}) == "当たり"                 # E v2D-1.0 4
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


def _h6row(b=0.0, ar=1.0, ok=True):
    return {"a": ar + b, "a_ref": ar, "b": b, "a_ref_ok": 0.9 <= ar <= 1.1,
            "checks": {"null": ok, "sym": True, "psd": True, "svd": True, "layout": True, "roundoff": True}}


def check_h6():
    assert S.word_h6([_h6row(0.5), _h6row(-0.2)]) == "成立"
    assert S.word_h6([_h6row(0.51), _h6row(0.0)]) == "確かめられない（線の間）"
    assert S.word_h6([_h6row(1.0), _h6row(0.0)]) == "打ち切り (c) の証拠"
    assert S.word_h6([_h6row(0.99), _h6row(0.0)]) == "確かめられない（線の間）"
    assert S.word_h6([_h6row(0.0), _h6row(0.0, ok=False)]).startswith("読めない")
    assert S.word_h6([_h6row(0.0, ar=1.11)]).startswith("読まない")
    assert S.word_h6([_h6row(0.0, ar=0.89)]).startswith("読まない")
    assert abs(S.fit_slope([10, 100, 1e3, 1e4], [3e1, 3e2, 3e3, 3e4]) - 1) < 1e-12
    for kind, eps in (("band", 0.5), ("band", 0.02), ("corner", 0.1), ("corner", 0.02)):
        for bp in (10.0, 0.1):
            m = Mo.Mesh(32, S.thin_geo(kind, eps, 32, bp))
            ok, fmin = S.layout_check(m, eps)
            assert ok and abs(fmin - eps) < 1e-9, (kind, eps, bp, fmin)
            thin = [c for c in m.cells if abs(c["area"] * 32 * 32 - eps) < 1e-9]
            assert thin and (any if eps == 0.5 else all)(c["beta"] == bp for c in thin)
    assert S.thin_geo("corner", 0.5, 32, 10.0) is None and S.thin_geo("corner", 0.125, 32, 10.0) is not None
    assert not S.layout_check(Mo.Mesh(32, S.thin_geo("band", 0.1, 32, 10.0)), 0.02)[0]
    wrong = Mo.Geo(1, 0, (8 + 0.1) / 32, (24 + 0.5) / 32, 10.0)                    # the 0.1 piece is in phase "-"
    assert not S.layout_check(Mo.Mesh(32, wrong), 0.1)[0]
    assert S.ref_ok(0.9) and S.ref_ok(1.1) and not S.ref_ok(0.89) and not S.ref_ok(1.11)


def check_spec_holes():
    """E #564 7453250400: the spec's constants, the pairs read, the L2 denominator, the H6 rows and tool rows."""
    assert S.SPEC_QS == (9, 17, 25, 33) and S.SPEC_PHASES == (1 / 8, 1 / 4, 3 / 8, 1 / 2)
    assert S.SPEC_RATIOS == (1.0, 10.0, 1e3, 0.1, 1e-3) and S.DELTA == 1.0 / 16 and S.COND_LINE == (0.5, 1.0)
    assert S.COND_NS == (32, 64) and S.COND_RATIOS == (10.0, 100.0, 1e3, 1e4)
    assert S.COND_LAYOUTS == (("band", 0.5), ("band", 0.1), ("band", 0.02), ("corner", 0.1), ("corner", 0.02))
    assert (S.LINE_FLUX_EDGE, S.LINE_FLUX_INT, S.LINE_NEAR) == (0.8, 1.8, 1.8) and S.SPEC_2D_FIXED
    ns = [16 * q for q in S.SPEC_QS]
    e = [n ** -2.0 for n in ns]
    e[0] = e[1] * 5.0                                       # the first pair broken: only the last two are read
    assert all(abs(v - 2) < 1e-12 for v in S.slopes(e, ns))
    e = [n ** -2.0 for n in ns]
    e[3] = e[2] * (ns[2] / ns[3]) ** 3                      # the last pair 3: read
    sl = S.slopes(e, ns)
    assert abs(sl[0] - 2) < 1e-12 and abs(sl[1] - 3) < 1e-12
    V = np.array([1.0, 3.0])                                # the denominator weighted: u = (1, 3), e = (1, 0)
    got = S.local_l2(np.array([1.0, 0.0]), np.array([1.0, 3.0]), V, np.array([True, False]))
    assert abs(got - 1.0 / math.sqrt((1 * 1 + 3 * 9) / 4.0)) < 1e-15
    bad = dict(_h6row(1.2))
    bad["checks"] = dict(bad["checks"], svd=False)
    assert S.word_h6([bad, _h6row(0.0)]).startswith("読めない")         # a failed row is never the stop (c)
    for eps in (0.1, 0.02):
        m = Mo.Mesh(32, S.thin_geo("band", eps, 32, 10.0))
        assert S.layout_check(m, eps)[0] and S.layout_check(m, eps + 5e-10)[0]
        assert not S.layout_check(m, eps + 2e-9)[0] and not S.layout_check(m, eps - 2e-9)[0]
    mixed = Mo.Geo(1, 0, (8 + 1 - 0.1) / 32, (24 + 1 - 0.1) / 32, 10.0)     # thin "+" at one line, "-" at the other
    assert not S.layout_check(Mo.Mesh(32, mixed), 0.1)[0]
    Q = np.linalg.qr(np.random.default_rng(3).standard_normal((6, 6)))[0]
    K = Q @ np.diag([1e-17, 1.0, 2.0, 5.0, 50.0, 100.0]) @ Q.T
    K = 0.5 * (K + K.T)
    k, c = S.k_checks(K, True)
    assert abs(k - 100.0) < 1e-9 and all(c.values())
    Kn = K.copy()
    Kn[0, 1] += 1e-3                                         # not symmetric: the SVD's kappa differs
    assert not S.k_checks(Kn, True)[1]["svd"] and "svd" not in S.k_checks(Kn, False)[1]
    Kr = np.diag([0.0, 1.0, 1.0, 1.0, 1.0, 1e23])           # kappa 1e23: kappa 2.2e-16 > 1e-6
    kr, cr = S.k_checks(Kr, False)
    assert kr > 1e22 and not cr["roundoff"]


def test_spec_holes():
    check_spec_holes()


def test_h6():
    check_h6()


def check_l2_regions():
    """E v2D-1.0 2-3: area weights, nested regions."""
    assert S.z_l2_weights()["ok"]
    V = np.array([1.0, 3.0])
    assert abs(S.local_l2(np.array([1.0, 0.0]), np.ones(2), V, np.array([True, True])) - 0.5) < 1e-15
    m = Mo.Mesh(32, S.geo((1, 2), 0.25, 10.0))
    xc = m.centroids()
    R = S.regions(m, m.g.dist(xc[:, 0], xc[:, 1]))
    cut = np.array([c["cut"] for c in m.cells])
    assert np.all(R["近傍"][cut]) and not np.any(R["内部"][cut]) and np.all(R["近傍"] ^ R["内部"])
    d = m.g.dist(xc[:, 0], xc[:, 1])
    assert np.array_equal(R["内部"], (d > 1.0 / 16) & ~cut)                       # E: delta = 1/16
    m8 = Mo.Mesh(8, S.geo((1, 2), 0.25, 10.0))                                    # h > delta: a cut sub-cell's
    x8 = m8.centroids()                                                           # centroid can be farther than delta
    R8 = S.regions(m8, m8.g.dist(x8[:, 0], x8[:, 1]))
    c8 = np.array([c["cut"] for c in m8.cells])
    assert np.any(m8.g.dist(x8[:, 0], x8[:, 1])[c8] > 1.0 / 16) and np.all(R8["近傍"][c8])


def test_l2_regions():
    check_l2_regions()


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
    (S, "H5 edge line", "LINE_FLUX_EDGE, LINE_FLUX_INT = 0.8, 1.8", "LINE_FLUX_EDGE, LINE_FLUX_INT = 0.7, 1.8"),
    (S, "H5 interior line", "LINE_FLUX_EDGE, LINE_FLUX_INT = 0.8, 1.8", "LINE_FLUX_EDGE, LINE_FLUX_INT = 0.8, 1.7"),
    (S, "L2 unweighted", "    return float(math.sqrt(np.sum(V[msk] * e[msk] ** 2) / np.sum(V[msk]))",
     "    return float(math.sqrt(np.mean(e[msk] ** 2))"),
    (S, "near not nested", "\"近傍\": (dist <= DELTA) | cut,", "\"近傍\": (dist <= DELTA),"),
    (S, "delta", "DELTA = 1.0 / 16", "DELTA = 1.0 / 8"),
    (S, "H6 hold line", "COND_LINE = (0.5, 1.0)", "COND_LINE = (0.6, 1.0)"),
    (S, "H6 stop line", "COND_LINE = (0.5, 1.0)", "COND_LINE = (0.5, 1.1)"),
    (S, "H6 ref band", "    return bool(0.9 <= ar <= 1.1)", "    return bool(0.8 <= ar <= 1.2)"),
    (S, "H6 bad rows counted", "    bad = [r for r in rows if not all(r[\"checks\"].values())]", "    bad = []"),
    (S, "layout phase", "    side = plus[thin].any() if abs(eps - 0.5) <= 1e-12 else plus[thin].all()",
     "    side = True"),
    (S, "slopes last pair only", "for i in (len(ns) - 3, len(ns) - 2)]", "for i in (len(ns) - 2, len(ns) - 2)]"),
    (S, "slopes first pairs", "for i in (len(ns) - 3, len(ns) - 2)]", "for i in (0, 1)]"),
    (S, "L2 unweighted denom", "/ math.sqrt(np.sum(V * u ** 2) / np.sum(V)))", "/ math.sqrt(np.mean(u ** 2)))"),
    (S, "h6 bad rows used for stop", "    if any(r[\"b\"] >= line[1] for r in good):", "    if any(r[\"b\"] >= line[1] for r in rows):"),
    (S, "layout tol", "    return bool(abs(fr.min() - eps) <= 1e-9 and side), float(fr.min())",
     "    return bool(abs(fr.min() - eps) <= 1e-6 and side), float(fr.min())"),
    (S, "layout side all->any", "    side = plus[thin].any() if abs(eps - 0.5) <= 1e-12 else plus[thin].all()",
     "    side = plus[thin].any()"),
    (S, "kappa w[0]", "    return float(w[-1] / w[1]), w", "    return float(w[-1] / w[0]), w"),
    (S, "svd check dropped", "        c[\"svd\"] = bool(abs(sv[0] / sv[-2] - k) <= 1e-8 * k)", "        c[\"svd\"] = True"),
    (S, "roundoff dropped", "\"roundoff\": bool(k * 2.2e-16 <= 1e-6)}", "\"roundoff\": True}"),
    (S, "COND_NS", "COND_NS = (32, 64)", "COND_NS = (32,)"),
    (S, "ratios", "COND_RATIOS = (10.0, 100.0, 1e3, 1e4)", "COND_RATIOS = (10.0, 100.0, 1e3)"),
    (S, "layouts drop band 0.02", "(\"band\", 0.1), (\"band\", 0.02), (\"corner\"", "(\"band\", 0.1), (\"corner\""),
    (S, "SPEC_QS", "SPEC_QS = (9, 17, 25, 33)", "SPEC_QS = (9, 17, 25)"),
    (S, "corner t", "    t = math.sqrt(2 * eps)", "    t = math.sqrt(eps)"),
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
                  "word_h9", "h123", "structure", "floor_of", "geo", "under_floor", "regions", "local_l2", "z_l2_weights",
                  "thin_geo", "layout_check", "fit_slope", "word_h6", "ref_ok", "k_checks", "kappa", "slopes"):
            monkeypatch.setattr(S, k, getattr(mut, k))
        for k in [x for x in vars(mut) if x.isupper()]:      # the spec's constants too (E #564)
            monkeypatch.setattr(S, k, getattr(mut, k))
    failed = False
    for fn in (check_mesh, check_exact, check_flux, check_spec_holes, check_h6, check_l2_regions, check_tools, check_words, check_interior_mean, check_tolerance_large_grid):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name
