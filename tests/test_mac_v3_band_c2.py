"""#145 (c-2): form Ploc(8, 2) on top of form P (D's #518 94.1 (c-2), head beb4879; B #145 7468406361; F #589 7468389580):
prototypes/mac_v3/band_c2.py -- the step's system, the gauge, D's table copied, the lines, the stops."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from prototypes.mac_v3 import band_c1 as BC   # noqa: E402
from prototypes.mac_v3 import band_c2 as B2   # noqa: E402


def test_q1_empty_band_is_form_p():
    B = BC.Band(16, 100.0, 0.0, 0.25)
    S = B2.Sub(B, 1, -1)
    u = BC.init_pert(B, "S")
    assert np.abs(B2.step_ploc(S, 0, u) - BC.step_P(B, 0, u)).max() <= 1e-10


def test_band_step_solves_and_keeps_the_constraint():
    """With a band (the gauge: one outer row dropped), the step's system is regular and the result divergence-free."""
    B = BC.Band(16, 1e3, BC.A23, 0.25)
    S = B2.Sub(B, 4, 1)
    u = BC.init_pert(B, "L")
    for k in range(B.nc):
        assert S.band_cells(k).any()
        u = B2.step_ploc(S, k, u)
        assert S.last_solve["res"] <= 1e-9 and np.abs(B.D @ u).max() <= 1e-10


def test_matrix_rhs_equals_columns():
    B = BC.Band(8, 10.0, BC.A23, 0.25)
    S = B2.Sub(B, 2, 1)
    rng = np.random.default_rng(1)
    U = np.stack([B.project(B.m[0], rng.standard_normal(128)) for _ in range(3)], 1)
    M = B2.step_ploc(S, 0, U)
    for j in range(3):
        assert np.abs(M[:, j] - B2.step_ploc(S, 0, U[:, j])).max() <= 1e-11


def test_uniform_and_momentum():
    B = BC.Band(16, 100.0, BC.A23, 0.25)
    S = B2.Sub(B, 4, 2)
    m2 = 256
    one = np.concatenate([np.ones(m2), np.zeros(m2)])
    assert np.abs(B2.step_ploc(S, 0, one) - one).max() <= 1e-10
    u = BC.init_pert(B, "S")
    u1 = B2.step_ploc(S, 0, u)
    assert abs((B.m[1][:m2] * u1[:m2]).sum() - (B.m[0][:m2] * u[:m2]).sum()) <= 1e-12


def test_d_table_counts():
    rows = {k: BC.word(r1, r2, k[2]) for k, (r1, r2) in B2.D_CELLS_PLOC.items()}
    hit = sum(w == "当たり" for w in rows.values())
    unread = sum(w.startswith("読めない") for w in rows.values())
    assert (hit, unread, 12 - hit - unread) == B2.D_COUNTS_PLOC == (11, 0, 1)
    assert rows[(1e3, "L", BC.A23)] == "外れ"
    assert "11・0・1" in B2.PRED["升目（Ploc）"]["D"] and "2.99・2.99" in B2.PRED["升目（Ploc）"]["D"]
    assert B2.K1_D == (1.581e-03, 3.975e-04, 9.952e-05) and (B2.QL, B2.WL) == (8, 2) and B2.D_HEAD == "beb4879"


def test_line_and_hard_ok():
    assert B2.line(10.0) == 1e-9 and B2.line(1e6) == pytest.approx(100 * 1e6 * 128 * np.finfo(float).eps)
    assert "max(1e-9, 100 × 密度比 × 4n × ε)" in B2.PRED["土台の堅い行"]["D"] and B2.PRE_FRACTION == 0.1
    v = {"growth_minus_1": 1e-12, "mass": 0.0, "momentum": 1e-15, "uniform": 2e-8, "line": B2.line(1e6)}
    assert B2.hard_ok({1e6: v}) and B2.hard_ok({1e6: v}, 0.1)
    for q in ("growth_minus_1", "mass", "momentum", "uniform"):
        w = dict(v, **{q: 0.2 * v["line"]})
        assert B2.hard_ok({1e6: w}) and not B2.hard_ok({1e6: w}, 0.1), q
        w = dict(v, **{q: 1.1 * v["line"]})
        assert not B2.hard_ok({1e6: w}), q


def test_cost_rows():
    c = B2.cost_rows()
    assert c["0.25"] == {"global_pressure": 8.0, "band_systems": 64.0, "iterations": 0}


def _hv(bad=None):
    v = {"growth_minus_1": 1e-15, "mass": 0.0, "momentum": 1e-16, "uniform": 1e-15, "line": 1e-9}
    out = {r: dict(v) for r in B2.HARD_RATIOS}
    if bad:
        out[1e6][bad] = 1.0
    return out


def test_words():
    cells = {k: {"word": BC.word(r1, r2, k[2])} for k, (r1, r2) in B2.D_CELLS_PLOC.items()}
    w = B2.words({"P_0": _hv()}, {"Ploc_0": _hv()}, cells, {})
    assert w["summary"] == {"土台の堅い行": "当たり", "堅い_Ploc": "当たり", "升目_Ploc": "11・0・1", "全体_Ploc": "成立しない"}
    assert w["same_as_model"] == 12
    assert B2.words({"P_0": _hv("uniform")}, {"Ploc_0": _hv()}, cells, {})["summary"]["土台の堅い行"] == "外れ"


def _boom(*a, **k):
    raise AssertionError("must not run")


def test_main_stops(tmp_path, monkeypatch):
    out = tmp_path / "o.json"
    out.write_text("keep")
    monkeypatch.setattr(B2, "tools", _boom)
    assert B2.main([str(out)]) == 2 and out.read_text() == "keep"
    monkeypatch.setattr(B2, "tools", lambda: ({"K0": False}, {}))
    monkeypatch.setattr(B2, "hard", _boom)
    o2 = tmp_path / "o2.json"
    assert B2.main([str(o2)]) == 1 and json.load(open(o2))["words"] == {"all": "読まない（道具の行）"}
    # the base hard rows fail: the cells are not read
    monkeypatch.setattr(B2, "tools", lambda: ({"K0": True}, {}))
    monkeypatch.setattr(B2, "hard", lambda form, a, **k: _hv("uniform"))
    monkeypatch.setattr(B2, "cells_ploc", _boom)
    o3 = tmp_path / "o3.json"
    assert B2.main([str(o3)]) == 1
    assert json.load(open(o3))["words"]["all"].startswith("読まない（土台の堅い行")


# ---------------------------------------------------------------- E #590 7469168258
def test_pre_is_the_most_severe_setting(monkeypatch):
    assert B2.PRE_RATIO == max(B2.HARD_RATIOS) == 1e6 and B2.PRE_C == max(BC.CS) == 0.25 and B2.PRE_FRACTION == 0.1
    seen = []
    monkeypatch.setattr(B2, "hard", lambda form, a, ratios=None, C=None: seen.append((form, a, ratios, C)) or {})
    out = B2.pre_rows()
    assert sorted(out) == ["P_0", "P_2/3"]
    assert sorted(seen) == [("P", 0.0, (1e6,), 0.25), ("P", BC.A23, (1e6,), 0.25)]


def test_tool_lines_pinned():
    assert B2.TOOL_LINES == {"K0": 1e-10, "K1": 1e-3, "K1_res": 1e-9, "K2": 0.01}
    assert B2.K2_D == (10.0, "L", 2.0 / 3.0, 3.93) and B2.D_CELLS_PLOC[(10.0, "L", BC.A23)][0] == 3.93


def test_hard_growth_sign(monkeypatch):
    """A map that grows (norm 1.5) gives growth_minus_1 = +0.5 and fails the line."""
    monkeypatch.setattr(BC, "N", 8)
    monkeypatch.setattr(BC, "one_step_norm", lambda B, k, form: 1.5)
    rows = B2.hard("P", 0.0, ratios=(10.0,))
    assert rows[10.0]["growth_minus_1"] == pytest.approx(0.5) and not B2.hard_ok(rows)


def test_cells_ratios(monkeypatch):
    monkeypatch.setattr(B2, "seqd_ploc", lambda ratio, a, ic, Cs=BC.CS: ([8.0, 2.0, 0.5], 1e-12))
    rows = B2.cells_ploc()
    assert len(rows) == 12 and all(v["r"] == [4.0, 4.0] and v["word"] == "当たり" for v in rows.values())
    monkeypatch.setattr(B2, "seqd_ploc", lambda ratio, a, ic, Cs=BC.CS: ([8.0, 4.0, 0.5], 1e-12))
    assert B2.cells_ploc()[(10.0, "L", 0.0)]["r"] == [2.0, 8.0]


def test_asym_ratio_count(monkeypatch):
    monkeypatch.setattr(B2, "seqd_ploc", lambda ratio, a, ic, Cs=BC.CS: ([2.0 ** -j for j in range(len(Cs) - 1)], 0.0))
    out = B2.asym_ploc()
    assert set(out) == {"L", "S"} and all(len(v["r"]) == len(BC.ASYM_CS) - 2 == 5 for v in out.values())
    assert all(r == pytest.approx(2.0) for v in out.values() for r in v["r"])


def test_overall_word_with_unreadable():
    cells = {k: {"word": "当たり"} for k in B2.D_CELLS_PLOC}
    assert B2.words({"P_0": _hv()}, {"Ploc_0": _hv()}, cells, {})["summary"]["全体_Ploc"] == "成立"
    cells[(10.0, "L", 0.0)]["word"] = "読めない（位相で散る）"
    assert B2.words({"P_0": _hv()}, {"Ploc_0": _hv()}, cells, {})["summary"]["全体_Ploc"] == "成立しない"
