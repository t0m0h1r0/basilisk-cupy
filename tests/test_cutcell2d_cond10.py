"""#145 G6 condition 10, the separate check (B #145 7482944841 2; D #518 102.3 f82900d; E v137-1.0 #145 7483080546):
prototypes/cutcell2d/cond10.py -- E's lines copied, the grids, the readings, the word table, the stops."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from prototypes.cutcell2d import cond10 as C   # noqa: E402
from prototypes.cutcell2d import model as Mo   # noqa: E402
from prototypes.cutcell2d import stage1 as S1  # noqa: E402
from prototypes.cutcell2d import stage1b as SB  # noqa: E402


def test_e_lines_pinned():
    assert (C.LINE_HI, C.BAND_2, C.RATIO_TOL, C.CTRL_BAND) == (3.8, (1.5, 2.4), 0.2, (1.8, 2.2))
    assert (C.TK1_REC_TOL, C.TK1_SELF_TOL, C.TK2_JUMP, C.TK2_SRC) == (1e-3, 1e-9, 1e-6, 1e-5)
    assert C.TK1_REC == {("M", "際セル"): 1.028e-02, ("M", "内部"): 1.552e-02, ("C0", "際セル"): 1.045e-02, ("C0", "内部"): 2.859e-03}
    assert (C.TK3_FRAC, C.TK3_DMAX, C.TK3_DTOL) == ((0.17, 0.21), 0.1677, 0.005)
    assert (C.TK4_C0, C.TK4_MC1, C.TK4_IDENT, C.TK7_BAND, C.TK8_ADD, C.TK8_TOL) == (1e-12, 1e-8, 1e-10, (1.6, 2.4), 0.37, 1e-12)
    assert (C.TK9_NS, C.TK9_FRAC) == ((48, 64, 96, 144), 0.1)
    assert C.TA_REC == {48: (8.28e-04, 7.45e-04, 1.37e-03), 80: (6.61e-05, 6.46e-05, 1.28e-04)}
    assert (C.NEAR, C.FAR, C.DRAWS, C.D_HEAD) == (1 / 16, 1 / 8, 3, "f82900d")
    assert "3.8" in C.PRED["R-1"]["E"] and "1.5〜2.4" in C.PRED["R-1"]["E"] and "20 %" in C.PRED["R-1"]["E"]
    assert "1.8〜2.2" in C.PRED["R-1"]["E"]


def test_grids_one_phase():
    assert C.QS == (9, 17, 25, 33) and C.NS == (144, 272, 400, 528)
    assert all(C.frac_phase(q) == 0.25 for q in C.QS)
    assert [C.frac_phase(q) for q in (3, 5, 7, 9)] == [0.75, 0.25, 0.75, 0.25]   # D's small set: two phases


def test_problem_geometry():
    g = C.geo_new()
    assert (g.p, g.q, g.r) == (1, 2, 10.0) and (g.xi0, g.xi1) == (6.25 / 16, 10.25 / 16)


def test_exact_reduces_to_stage1():
    g = S1.geo(C.CFG, C.A_PH, C.RATIO)
    a, b = Mo.Exact(g), C.ExactMean(g, 0.0, 0.0)
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 1, 300), rng.uniform(0, 1, 300)
    be = C.beta_of(g, g.psi(x, y))
    assert np.abs(a.u(x, y) - b.u(x, y)).max() <= 1e-14
    for fa, fb in zip(a.flux(x, y, be), b.flux(x, y, be)):
        assert np.abs(fa - fb).max() <= 1e-12
    assert np.abs(SB.source(g, a, x, y, be) - C.source(g, b, x, y, be)).max() <= 1e-10


def test_far3_definitions():
    gr = C.Grid(48)
    rng = np.random.default_rng(2)
    phi = gr.u + 1e-3 * rng.standard_normal(gr.u.size)
    e = phi - gr.u
    far, inner = gr.dist > C.FAR, gr.dist > C.NEAR
    a, b, c = gr.far3(phi)
    assert a == pytest.approx(np.abs(e[far] - e[inner].mean()).max() / gr.umax)
    assert b == pytest.approx(np.abs(e[far] - e[far].mean()).max() / gr.umax)
    assert c == pytest.approx((e[far].max() - e[far].min()) / gr.umax)
    assert np.allclose(gr.far3(phi + 5.0), (a, b, c), rtol=0, atol=1e-12)


def test_kt_apply_equals_dense():
    from prototypes.cutcell2d import tline as TL
    gr = C.Grid(32)
    K, _ = TL.K_T_dense(gr.m)
    kp = gr.kt_apply(gr.u)
    assert np.abs(kp - K @ gr.u).max() <= 1e-9 * np.abs(kp).max()


def test_last2_is_last_two_pairs():
    v = [1.0, 2.0 ** -2, 2.0 ** -5, 2.0 ** -9]
    ns = [1, 2, 4, 8]
    assert C.last2(v, ns) == pytest.approx([3.0, 4.0])


def test_keys_biggest_first():
    ks = C.keys()
    assert len(ks) == 12 and ks[0][1] == 33 and ks[-1][1] == 9 and set(f for f, _ in ks) == set(C.FORMS)


# ---------------------------------------------------------------- the word table
def _valid(f, q, r):
    """A case record whose solves are valid (row 1b silent): residual 0, (M) flags 0, the last grid's draws."""
    r.update(form=f, q=q, res=0.0, gmres={"flag": 0} if f == "M" else None)
    if q == C.QS[-1]:
        r.update(pert_res=[0.0] * C.DRAWS, pert_gmres=[{"flag": 0}] * C.DRAWS if f == "M" else None)
    return r


def _recs(p_m=(4.0, 4.0, 4.0), p_c=2.0, ratio=None, floor=0.0, m_scale=1e-3):
    """Errors c n^-p per arm / reading (exact slopes); (M)'s R1c optionally set so that (M)/(C0) at the last three
    grids is `ratio` (a list of 3)."""
    out = {}
    for f in C.FORMS:
        for j, q in enumerate(C.QS):
            n = 16 * q
            if f == "M":
                r1 = [m_scale * n ** -p for p in p_m]
            else:
                r1 = [1e-2 * n ** -p_c] * 3
            out[(f, q)] = _valid(f, q, {"R1": r1, "floor": [floor] * 3})
    if ratio is not None:
        for j, q in enumerate(C.QS[-3:]):
            out[("M", q)]["R1"][2] = ratio[j] * out[("C0", q)]["R1"][2]
    return out


def test_word_rows():
    assert C.word_r1(False, _recs())[1] == "1"
    assert C.word_r1(True, _recs(p_c=3.0))[0] == "読まない（対照が 2 次に見えない）"
    assert C.word_r1(True, _recs(floor=1.0))[1] == "2"
    assert C.word_r1(True, _recs()) == ("層の外でも内部の高次が保たれる", "3")
    assert C.word_r1(True, _recs(p_m=(2.0, 2.0, 2.0)))[1] == "4"
    assert C.word_r1(True, _recs(p_m=(1.2, 2.0, 2.0)))[1] == "5a"
    assert C.word_r1(True, _recs(p_m=(3.0, 2.0, 2.0)))[1] == "5b"
    assert C.word_r1(True, _recs(p_m=(4.0, 2.0, 4.0)))[1] == "5c"


def test_word_ratio_band():
    """Row 4 needs (M)/(C0) on R1c within +-20 % of the geometric mean at the last three grids; outside: 5d. The ratio
    moves only when (M)'s and (C0)'s slopes differ: (C0) 2.19, (M)'s R1c 1.51 -> -21 %, +2 %, +24 %."""
    assert C.word_r1(True, _recs(p_m=(2.0, 2.0, 2.0)))[1] == "4"
    bad = _recs(p_m=(2.0, 2.0, 1.51), p_c=2.19)
    assert all(1.5 <= s <= 2.4 for s in C.m_slopes(bad)) and C.control_ok(bad)[0]
    dev = C.ratio_rows(bad)[1]
    assert dev[0] < -0.2 and dev[2] > 0.2
    assert C.word_r1(True, bad)[1] == "5d"
    ok = _recs(p_m=(2.0, 2.0, 1.8), p_c=2.0)
    assert max(abs(d) for d in C.ratio_rows(ok)[1]) <= 0.2 and C.word_r1(True, ok)[1] == "4"


def test_word_boundaries():
    e = 1e-4
    assert C.word_r1(True, _recs(p_m=(3.8 + e,) * 3))[1] == "3"
    assert C.word_r1(True, _recs(p_m=(3.8 - e,) * 3))[1] == "5b"
    assert C.word_r1(True, _recs(p_m=(1.5 + e,) * 3))[1] == "4"
    assert C.word_r1(True, _recs(p_m=(1.5 - e,) * 3))[1] == "5a"
    assert C.word_r1(True, _recs(p_m=(2.4 - e,) * 3))[1] == "4"
    assert C.word_r1(True, _recs(p_m=(2.4 + e,) * 3))[1] == "5b"
    assert C.word_r1(True, _recs(p_c=2.2 + e))[0] == "読まない（対照が 2 次に見えない）"
    assert C.word_r1(True, _recs(p_c=1.8 - e))[0] == "読まない（対照が 2 次に見えない）"


def test_word_no_value():
    """A zero read value: row 1b (c) (res <= 0.1 x 0 fails at a residual > 0) before the 'otherwise' row; with
    residual 0 the 'otherwise' row."""
    r = _recs()
    r[("M", 33)]["R1"][0] = 0.0
    assert C.word_r1(True, r)[1] == "else"
    r[("M", 33)]["res"] = 1e-16
    assert C.word_r1(True, r)[1] == "1b"


def test_floor_counts_every_arm():
    r = _recs()
    r[("C1", 33)]["floor"][1] = r[("C1", 33)]["R1"][1]          # 10 x floor > value
    assert C.floor_used(r) and C.word_r1(True, r)[1] == "2"


def test_ratio_rows():
    r = _recs(p_m=(2.0, 2.0, 2.0), ratio=[0.2, 0.2, 0.2])
    v, dev = C.ratio_rows(r)
    assert v == pytest.approx([0.2] * 3) and max(abs(d) for d in dev) <= 1e-12


# ---------------------------------------------------------------- the stops
def _boom(*a, **k):
    raise AssertionError("must not run")


def test_main_stops(tmp_path, monkeypatch):
    out = tmp_path / "o.json"
    out.write_text("keep")
    monkeypatch.setattr(C, "tools", _boom)
    assert C.main([str(tmp_path / "runs"), str(out)]) == 2 and out.read_text() == "keep"
    monkeypatch.setattr(C, "tools", lambda: {**{k: {"ok": k != "TK4"} for k in C.TOOL_ROWS}, "ok": False})
    monkeypatch.setattr(C, "one", _boom)
    o2 = tmp_path / "o2.json"
    assert C.main([str(tmp_path / "runs2"), str(o2)]) == 1
    assert json.load(open(o2))["words"] == {"R-1": "読まない（道具の行）", "row": "1"}


def test_main_end_to_end_small(tmp_path, monkeypatch):
    """The real main path through the record write, with one small grid per arm faked into the 4 grids."""
    monkeypatch.setattr(C, "tools", lambda: {**{k: {"ok": True} for k in C.TOOL_ROWS}, "ok": True})
    fake = {}

    def small(form, q):
        if form not in fake:
            gr = C.Grid(32)
            phi = gr.solve(form)[0]
            fake[form] = gr.far3(phi)
        n = 16 * q
        s = (n / 144.0) ** -2
        return {"form": form, "q": q, "n": n, "R1": [x * s for x in fake[form]], "floor": [0.0] * 3, "res": 0.0,
                "gmres": {"flag": 0} if form == "M" else None, "pert_res": [0.0] * 3,
                "pert_gmres": [{"flag": 0}] * 3 if form == "M" else None,
                "regs": {"内部": 1e-3 * s, "近傍": 1e-3 * s}, "profile": [1e-3 * s, 2e-3 * s, None],
                "resid": {"max": 1.0, "cells_from_interface": 2.0}, "rk": 1e-6 * s, "subtracted": 1e-9, "subtracted_over_max_rhs": 1e-8}
    monkeypatch.setattr(C, "one", small)
    monkeypatch.setenv("WORKERS", "1")
    out = tmp_path / "o.json"
    assert C.main([str(tmp_path / "runs"), str(out)]) == 0
    rec = json.load(open(out))
    assert rec["words"]["row"] in ("4", "5d", "1") and set(rec["records"]) == {"R-2", "R-3", "R-4", "R-5", "R-6"}
    assert len(rec["cases"]) == 12 and rec["grids"]["frac_6.25q"] == [0.25] * 4
    assert rec["words"]["row_1b"] == {} and len(rec["solve_table"]) == 12



# ---------------------------------------------------------------- the tool rows use their lines (small grids)
@pytest.mark.parametrize("fun,const,bad", [
    ("tk1", "TK1_REC_TOL", 0.0), ("tk1", "TK1_SELF_TOL", 0.0), ("tk2", "TK2_JUMP", 0.0), ("tk2", "TK2_SRC", 0.0),
    ("tk7", "TK7_BAND", (2.0, 2.4)), ("tk8", "TK8_TOL", -1.0), ("ta", "TA_TOL", 0.0)])
def test_tool_rows_use_lines(monkeypatch, fun, const, bad):
    assert getattr(C, fun)()["ok"]
    monkeypatch.setattr(C, const, bad)
    assert not getattr(C, fun)()["ok"]


@pytest.mark.parametrize("const,bad", [("TK3_FRAC", (0.19, 0.21)), ("TK3_DTOL", 0.0)])
def test_tk3_lines(monkeypatch, const, bad):
    assert C.tk3(ns=(80,))["ok"]
    monkeypatch.setattr(C, const, bad)
    assert not C.tk3(ns=(80,))["ok"]


@pytest.mark.parametrize("const,bad", [("TK4_C0", 0.0), ("TK4_MC1", 1.0), ("TK4_IDENT", 0.0)])
def test_tk4_lines(monkeypatch, const, bad):
    assert C.tk4(ns=(48,))["ok"]
    monkeypatch.setattr(C, const, bad)
    assert not C.tk4(ns=(48,))["ok"]


def test_tk9_line(monkeypatch):
    r = C.tk9(ns=(48,))
    assert r["ok"] and set(r["48"]["rows"]) == {"R1a", "R1b", "R1c"}
    monkeypatch.setattr(C, "TK9_FRAC", 0.0)
    assert not C.tk9(ns=(48,))["ok"]


def test_tk5_uses_new_problem(monkeypatch):
    seen = []
    real = C.geo_new
    monkeypatch.setattr(C, "geo_new", lambda *a, **k: seen.append(1) or real(*a, **k))
    s = C.structure("C1", n=16)
    assert seen and set(s) == {"sym", "min_eig", "null", "colsum", "step"}


def test_control_needs_both_arms():
    """The control holds only when (C0) AND (C1) are second order: (C1) alone off -> not read."""
    r = _recs()
    for q in C.QS:
        r[("C1", q)]["R1"] = [1e-2 * (16 * q) ** -3.0] * 3
    assert not C.control_ok(r)[0] and C.word_r1(True, r)[0] == "読まない（対照が 2 次に見えない）"


# ---------------------------------------------------------------- E #598 7484534364 Major 1 (the gate's aggregation, range, the floor and records)
def test_tools_every_row_counts(monkeypatch):
    """tools(): ok only when EVERY row is ok; each row alone failing makes it false; every row is listed."""
    assert set(C._TOOL_FUNS) == set(C.TOOL_ROWS) and len(C.TOOL_ROWS) == 11
    assert "TK9b" in C.TOOL_ROWS and "TA" in C.TOOL_ROWS
    for name in C.TOOL_ROWS:
        funs = {k: (lambda: {"ok": True}) for k in C.TOOL_ROWS}
        monkeypatch.setattr(C, "_TOOL_FUNS", funs)
        assert C.tools()["ok"]
        funs = dict(funs, **{name: (lambda: {"ok": False})})
        monkeypatch.setattr(C, "_TOOL_FUNS", funs)
        assert not C.tools()["ok"], name


def test_tool_rows_default_ranges():
    import inspect
    assert inspect.signature(C.tk3).parameters["ns"].default == C.NS
    assert inspect.signature(C.tk4).parameters["ns"].default == C.NS
    assert inspect.signature(C.tk9).parameters["ns"].default == C.TK9_NS
    assert inspect.signature(C.tk9b).parameters["q"].default == C.TK9B_Q == 17


def test_tk3_every_grid_counts():
    """N = 48's far share (0.167) is under the line, N = 80's inside: the pair fails."""
    assert C.tk3(ns=(80,))["ok"] and not C.tk3(ns=(80, 48))["ok"] and not C.tk3(ns=(48, 80))["ok"]


class _FakeGrid:
    def __init__(self, n, bad_n=None):
        self.f0 = np.array([1.0, -1.0 + (1e-6 if n == bad_n else 0.0)])
        self.f = np.array([1.0, -0.5])

    def uncut_max(self, form):
        return {"sum_rho": 0.5, "sum_rhs": 0.5, "sum_abs_rhs": 1.5}


def test_tk4_every_grid_counts(monkeypatch):
    monkeypatch.setattr(C, "kt_dense_diff", lambda: 0.0)
    monkeypatch.setattr(C, "Grid", lambda n: _FakeGrid(n))
    assert C.tk4(ns=(1, 2, 3))["ok"]
    for bad in (1, 2, 3):
        monkeypatch.setattr(C, "Grid", lambda n, b=bad: _FakeGrid(n, b))
        assert not C.tk4(ns=(1, 2, 3))["ok"], bad
    monkeypatch.setattr(C, "Grid", lambda n: _FakeGrid(n))
    monkeypatch.setattr(C, "kt_dense_diff", lambda: 1e-6)
    assert not C.tk4(ns=(1, 2, 3))["ok"]


def test_tk1_both_arms():
    r = C.tk1()
    assert set(r["rec"]) == {"M|際セル", "M|内部", "C0|際セル", "C0|内部"}
    assert set(r["self"]) == {"%s|%s" % (f, g) for f in ("M", "C0") for g in ("際セル", "近傍", "内部", "全")}


def test_tk5_both_arms(monkeypatch):
    good = {"sym": 0.0, "min_eig": 0.0, "null": 1, "colsum": 0.0, "step": 1.0}
    seen = []
    monkeypatch.setattr(C, "structure", lambda f, n=48: seen.append(f) or dict(good))
    assert C.tk5()["ok"] and sorted(seen) == ["C1", "M"]
    for badf in ("M", "C1"):
        monkeypatch.setattr(C, "structure", lambda f, n=48, b=badf: dict(good, null=2 if f == b else 1))
        assert not C.tk5()["ok"], badf


@pytest.mark.parametrize("bad", ["R1a", "R1b", "R1c"])
def test_tk9_every_reading_counts(monkeypatch, bad):
    monkeypatch.setattr(C, "tk9_rows", lambda gr, a, b: {k: ((1.0 if k == bad else 0.0), 1.0) for k in ("R1a", "R1b", "R1c")})
    assert not C.tk9(ns=(32,))["ok"]


def test_tk9b_ladder_lines_pinned():
    from prototypes.cutcell2d import tline as TL
    assert C.TK9B_LADDER == (1e-10, 1e-11, 1e-12) and C.TK9B_LADDER[-1] == TL.GMRES_RTOL
    assert (C.TK9B_Q, C.TK9B_D1_FRAC, C.TK9B_GROW, C.TK9B_TINY) == (17, 0.1, 2.0, 1e-3)


def test_ladder_ok_rows():
    good = {k: [1.0 + 1e-3, 1.0 + 1e-4, 1.0] for k in ("R1a", "R1b", "R1c")}     # D0 9e-4, D1 1e-4
    assert C.ladder_ok(good)[0]
    # D1 just over R/10 on one reading only
    one = dict(good, R1b=[1.0 + 0.5, 1.0 + 0.1001, 1.0])
    ok, rows = C.ladder_ok(one)
    assert not ok and [k for k, v in rows.items() if not v["ok"]] == ["R1b"]
    assert C.ladder_ok(dict(good, R1b=[1.0 + 0.5, 1.0 + 0.0999, 1.0]))[0]
    # every reading over R/10
    assert not any(v["ok"] for v in C.ladder_ok({k: [2.0, 1.5, 1.0] for k in good})[1].values())
    # D1 grows: D1 > 2 D0 and D1 > R/1000 -> fails; D1 = 2 D0 holds
    assert not C.ladder_ok(dict(good, R1c=[1.0 + 0.011, 1.0 + 0.01, 1.0]))[0]       # D0 1e-3, D1 1e-2
    assert C.ladder_ok(dict(good, R1c=[1.0 + 0.0075, 1.0 + 0.005, 1.0]))[0]        # D0 2.5e-3, D1 5e-3 = 2 D0
    # both under the floor: D1 > 2 D0 but D1 <= R/1000 -> holds
    assert C.ladder_ok(dict(good, R1a=[1.0 + 1.1e-4, 1.0 + 1e-4, 1.0]))[0]          # D0 1e-5, D1 1e-4 = R/1e4
    assert not C.ladder_ok(dict(good, R1a=[1.0 + 2.1e-3, 1.0 + 2e-3, 1.0]))[0]      # D1 2e-3 > R/1000, > 2 D0
    assert not C.ladder_ok({})[0]


class _FakeLadderGrid:
    def __init__(self, n):
        self.n, self.calls = n, []

    def solve(self, form, rtol=None):
        self.calls.append((form, rtol))
        return np.full(3, rtol), 0.0, {"flag": 0}, []

    def far3(self, phi):
        r = float(phi[0])
        return (1.0 + r, 1.0 + 2 * r, 1.0 + 3 * r)


def test_tk9b_runs_the_ladder(monkeypatch):
    made = []
    monkeypatch.setattr(C, "Grid", lambda n: made.append(_FakeLadderGrid(n)) or made[-1])
    r = C.tk9b()
    assert made[0].n == 272 and made[0].calls == [("M", 1e-10), ("M", 1e-11), ("M", 1e-12)]
    assert r["ok"] and r["R"]["R1b"] == [1.0 + 2e-10, 1.0 + 2e-11, 1.0 + 2e-12] and len(r["ladder"]) == 3
    monkeypatch.setattr(C, "ladder_ok", lambda R: (False, {}))
    assert not C.tk9b()["ok"]


def test_tk9b_small_grid():
    """The real solves on a small grid (q = 2, N = 32): the ladder runs and is read."""
    r = C.tk9b(q=2)
    assert len(r["ladder"]) == 3 and all(len(v) == 3 for v in r["R"].values()) and isinstance(r["ok"], bool)


@pytest.mark.parametrize("form", C.FORMS)
def test_one_real_floor_and_records(monkeypatch, form):
    """The real one() on a small grid (N = 32, made the last grid): the floor from the draws is > 0 and < 1e-12;
    rk = SB.rk_ratio of the arm's right side; the residual scaled by max|f / area|."""
    monkeypatch.setattr(C, "QS", (1, 2))
    rec = C.one(form, 2)
    assert len(rec["floor"]) == 3 and all(0.0 < v < 1e-12 for v in rec["floor"]), rec["floor"]
    assert rec["floor_max"] == pytest.approx(max(rec["floor"]))
    gr = C.Grid(32)
    assert rec["rk"] == SB.rk_ratio(gr.rhs(form)) and rec["rk"] > 0
    assert rec["subtracted"] == SB.subtracted(gr.rhs(form), gr.m.nP)
    rho, *_ = gr.resid(form)
    kp = gr.kt_apply(gr.u) if form == "M" else gr.k_apply(gr.u)
    manual = (kp + gr.rhs(form)) / gr.area / np.abs(gr.f / gr.area).max()
    assert np.allclose(rho, manual, rtol=0, atol=1e-12)
    assert rec["resid"]["max"] == pytest.approx(float(np.abs(manual[~gr.cut]).max()))
    assert rec["R1"] == list(gr.far3(gr.solve(form)[0]))


def test_word_not_finite():
    r = _recs()
    r[("M", 33)]["R1"][1] = float("nan")
    assert C.word_r1(True, r)[1] == "1b"


def test_control_and_ratio_use_the_right_entries():
    """(C1) vs (C0) and R1c (index 2) are told apart: distinct values per arm / reading."""
    r = _recs(p_m=(2.0, 2.0, 2.0))
    for q in C.QS:
        r[("C0", q)]["R1"] = [1e-2 * (16 * q) ** -2.0, 2e-2 * (16 * q) ** -2.0, 4e-2 * (16 * q) ** -2.0]
        r[("C1", q)]["R1"] = [3e-2 * (16 * q) ** -2.0] * 3
    v, _ = C.ratio_rows(r)
    assert v == pytest.approx([r[("M", q)]["R1"][2] / r[("C0", q)]["R1"][2] for q in C.QS[-3:]])
    for q in C.QS:
        r[("C1", q)]["R1"][2] = 1e-2 * (16 * q) ** -3.0          # only (C1)'s R1c off
    assert not C.control_ok(r)[0]


# ---------------------------------------------------------------- E v137-1.2 row 1b (F #145 7492154348 1)
def _rec(form="M", q=33, **kw):
    r = _valid(form, q, {"R1": [1e-4, 2e-4, 3e-4]})
    r["res"] = 1e-12
    r.update(kw)
    return r


def test_row_1b_conditions():
    assert C.RES_FRAC == 0.1 and C.solve_invalid(_rec()) == [] and C.solve_invalid(_rec("C1")) == []
    # (a) (M) only
    assert C.solve_invalid(_rec(gmres={"flag": 20})) == ["(a) flag=20"]
    assert C.solve_invalid(_rec(gmres=None)) == ["(a) flag missing"]
    assert C.solve_invalid(_rec(gmres={})) == ["(a) flag missing"]
    assert C.solve_invalid(_rec("C0", gmres=None)) == []
    # (b)
    for bad in (float("nan"), float("inf"), None):
        assert C.solve_invalid(_rec(res=bad)) == ["(b) res missing / not finite"], bad
    r = _rec()
    del r["res"]
    assert C.solve_invalid(r) == ["(b) res missing / not finite"]
    assert C.solve_invalid(_rec(R1=[1e-4, float("nan"), 1e-4])) == ["(b) R1 not finite"]
    # (c): the last three grids only, 0.1 x min(R1)
    assert C.solve_invalid(_rec(res=1e-5)) == [] and C.solve_invalid(_rec(res=1.0001e-5)) == ["(c) res > 0.1 x min(R1)"]
    for q in C.QS[-3:]:
        assert C.solve_invalid(_rec("C1", q, res=1e-3)) == ["(c) res > 0.1 x min(R1)"], q
    assert C.solve_invalid(_rec("C1", C.QS[0], res=1e-3)) == []
    # (d): the last grid's draws
    assert C.solve_invalid(_rec(pert_res=[0.0, float("nan"), 0.0])) == ["(d) draw res missing / not finite"]
    assert C.solve_invalid(_rec(pert_res=[0.0, 0.0])) == ["(d) draw res missing / not finite"]
    assert C.solve_invalid(_rec("C0", pert_res=None)) == ["(d) draw res missing / not finite"]
    assert C.solve_invalid(_rec(pert_res=[1.0] * 3)) == []                         # no size line on the draws
    assert C.solve_invalid(_rec(pert_gmres=[{"flag": 0}, {"flag": 20}, {"flag": 0}])) == ["(d) draw flag missing / != 0"]
    assert C.solve_invalid(_rec(pert_gmres=None)) == ["(d) draw flag missing / != 0"]
    assert C.solve_invalid(_rec(pert_gmres=[{"flag": 0}, {}, {"flag": 0}])) == ["(d) draw flag missing / != 0"]
    assert C.solve_invalid(_rec("C1", pert_gmres=None)) == []
    assert C.solve_invalid(_rec(q=25, pert_res=None, pert_gmres=None)) == []      # draws only on the last grid


def test_row_1b_word_and_order():
    r = _recs()
    assert C.invalid_cases(r) == {} and C.word_r1(True, r)[1] == "3"
    for f in C.FORMS:
        for q in C.QS:
            bad = _recs()
            bad[(f, q)]["res"] = float("nan")
            assert C.invalid_cases(bad) == {C.key_name((f, q)): ["(b) res missing / not finite"]}
            assert C.word_r1(True, bad) == (C.SOLVE_WORD, C.SOLVE_ROW) == ("読まない（解きの終わりの印）", "1b")
    missing = _recs()
    del missing[("C1", 17)]
    assert C.invalid_cases(missing) == {"C1_q17": ["no record"]}
    capped = _recs()
    capped[("M", 25)]["gmres"] = {"flag": 20}
    assert C.word_r1(False, capped)[1] == "1"                                    # the tool rows first
    ctrl = _recs(p_c=3.0)
    ctrl[("M", 25)]["gmres"] = {"flag": 20}
    assert C.word_r1(True, ctrl)[0] == "読まない（対照が 2 次に見えない）"       # row 1 (control) before 1b
    fl = _recs(floor=1.0)
    fl[("M", 25)]["gmres"] = {"flag": 20}
    assert C.word_r1(True, fl)[1] == "1b"                                        # 1b before row 2 (floor)
    t = C.solve_table(capped)
    assert t["M_q25"]["flag"] == 20 and t["M_q33"]["pert_flag"] == [0, 0, 0] and len(t) == 12


@pytest.mark.parametrize("form", C.FORMS)
def test_one_records_the_marks(monkeypatch, form):
    monkeypatch.setattr(C, "QS", (1, 2))
    rec = C.one(form, 2)
    assert rec["form"] == form and rec["q"] == 2 and rec["invalid"] == [] and len(rec["pert_res"]) == 3
    assert all(np.isfinite(rec["pert_res"]))
    if form == "M":
        assert [g["flag"] for g in rec["pert_gmres"]] == [0, 0, 0] and all("res" in g for g in rec["pert_gmres"])
    else:
        assert rec["pert_gmres"] is None
    rec0 = C.one(form, 1)
    assert rec0["pert_res"] == [] and rec0["invalid"] == []


def test_one_marks_a_capped_solve(monkeypatch):
    real = C.SB._solve

    def capped(m, f, ex, form, perturbs=(), rtol=None):
        out = real(m, f, ex, form, perturbs, rtol)
        out[-1]["gmres"] = dict(out[-1]["gmres"], flag=20)
        if perturbs:
            out[-1]["gmres_perturbs"][1] = dict(out[-1]["gmres_perturbs"][1], flag=20)
        return out
    monkeypatch.setattr(C.SB, "_solve", capped)
    monkeypatch.setattr(C, "QS", (1, 2))
    assert C.one("M", 1)["invalid"] == ["(a) flag=20"]
    assert C.one("M", 2)["invalid"] == ["(a) flag=20", "(d) draw flag missing / != 0"]


def test_tline_returns_draw_marks():
    from prototypes.cutcell2d import tline as TL
    gr = C.Grid(32)
    base, pert, info = TL.solve_T(gr.m, gr.f, gr.ex, perturbs=[np.zeros(gr.m.nP)] * 2, method="reduced")
    assert len(info["gmres_perturbs"]) == 2 and all(g["flag"] == 0 and np.isfinite(g["res"]) for g in info["gmres_perturbs"])
    assert info["gmres_perturbs"][0]["res"] == pert[0][2]


def test_tline_draw_marks_at_the_cap(monkeypatch):
    """A real cap (tiny stop, one restart of 2): the base and every draw report flag != 0."""
    from prototypes.cutcell2d import tline as TL
    monkeypatch.setattr(TL, "GMRES_RTOL", 1e-16)
    monkeypatch.setattr(TL, "GMRES_RESTART", 2)
    monkeypatch.setattr(TL, "GMRES_MAXITER", 1)
    gr = C.Grid(32)
    _b, _p, info = TL.solve_T(gr.m, gr.f, gr.ex, perturbs=[np.zeros(gr.m.nP)] * 2, method="reduced")
    assert info["gmres"]["flag"] != 0 and len(info["gmres_perturbs"]) == 2
    assert all(g["flag"] != 0 for g in info["gmres_perturbs"])
