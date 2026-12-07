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
            out[(f, q)] = {"R1": r1, "floor": [floor] * 3}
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
    r = _recs()
    r[("M", 33)]["R1"][0] = 0.0
    assert C.word_r1(True, r)[1] == "else"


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
        return {"q": q, "n": n, "R1": [x * s for x in fake[form]], "floor": [0.0] * 3,
                "regs": {"内部": 1e-3 * s, "近傍": 1e-3 * s}, "profile": [1e-3 * s, 2e-3 * s, None],
                "resid": {"max": 1.0, "cells_from_interface": 2.0}, "rk": 1e-6 * s, "subtracted": 1e-9, "subtracted_over_max_rhs": 1e-8}
    monkeypatch.setattr(C, "one", small)
    monkeypatch.setenv("WORKERS", "1")
    out = tmp_path / "o.json"
    assert C.main([str(tmp_path / "runs"), str(out)]) == 0
    rec = json.load(open(out))
    assert rec["words"]["row"] in ("4", "5d", "1") and set(rec["records"]) == {"R-2", "R-3", "R-4", "R-5", "R-6"}
    assert len(rec["cases"]) == 12 and rec["grids"]["frac_6.25q"] == [0.25] * 4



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
