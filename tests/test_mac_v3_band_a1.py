"""prototypes/mac_v3/band_a1 (#482 B 7674547001, E's (イ) 7672995256 1): case A1's cut points, the unequal Ploc step
against band_c2.step_ploc, the column formula against the prototype's VOF, and the summary's stop rules (i)-(iv)."""

import json
import os
import shutil
import tempfile

import numpy as np
import pytest

from prototypes.mac_v3 import band_a1 as A
from prototypes.mac_v3 import band_c1 as BC
from prototypes.mac_v3 import band_c2 as B2


def test_events_and_delta():
    assert A.events(0.25, 0.0, 0) == [] and A.events(0.25, 0.0, 3) == []        # a = 0: the edges cross at step ends
    ev = A.events(0.25, 2.0 / 3.0, 1)                                            # p0 = 2/3 + 1/4, p1 = 2/3 + 1/2: j = 1
    assert len(ev) == 1 and ev[0] == pytest.approx((1 - (2 / 3 + 0.25)) / 0.25)
    assert A.delta_of(0.25) == 1.0 and A.delta_of(1 / 16) == 0.25 and A.delta_of(1 / 64) == 1 / 16


def test_partition_known():
    m0, m1 = np.array([1.0, 2.0]), np.array([1.0, 2.0])
    assert list(A.partition(m0, m1, 1.0)) == [0.0, 1.0]                            # no change: one sub-interval
    th = A.partition(np.array([1.0]), np.array([4.0]), 1.0)                        # doubling: 1 -> 2 -> 4
    assert th[1] == pytest.approx(1 / 3) and th[-1] == 1.0


def test_column_formula_is_the_vof_and_eighths_are_band_c2():
    B = BC.Band(BC.N, 1e3, BC.A23, 0.25)
    Bq = BC.Band(BC.N, 1e3, BC.A23, 0.25 / 8)
    for k in range(B.nc):
        assert np.array_equal(A.mass_at(B, k, 0.0), B.m[k])
        for j in range(9):
            assert np.array_equal(A.mass_at(B, k, j / 8), Bq.m[k * 8 + j])
    S = B2.Sub(B, 8, A.W_BAND)
    u = BC.init_pert(B, "L")
    v1 = B2.step_ploc(S, 1, u)
    v2, res, q = A.step_ploc_w(B, 1, u, np.linspace(0.0, 1.0, 9))
    assert q == 8 and res < 1e-9 and np.abs(v1 - v2).max() <= 1e-10 * np.abs(v1).max()


def test_step_points_keep_events_and_ends():
    B = BC.Band(BC.N, 1e3, BC.A23, 0.25)
    for k in range(B.nc):
        ths = A.step_points_a1(B, k)
        assert ths[0] == 0.0 and ths[-1] == 1.0 and np.all(np.diff(ths) > 0)
        for e in A.events(B.C, B.a, k):
            assert np.min(np.abs(ths - e)) < 1e-12


def _fake_cells(word_of=lambda k: "当たり", cnt=4.0):
    out = {}
    for ratio in BC.RATIOS:
        for ic, a in BC.CELLS:
            k = "%g_%s_%s" % (ratio, ic, "0" if a == 0 else "2/3")
            out[k] = {"key": k, "d": [1e-3, 2.5e-4, 6e-5], "r": [4.0, 4.0], "gm": 4.0, "word": word_of(k),
                      "solve_res": 1e-14, "subintervals": {"%g" % C: cnt for C in BC.CS}}
    return out


def _run_main(monkeypatch, cells_val, hard_ok=True):
    monkeypatch.setattr(A, "tools", lambda full=True, dcode=None: ({"G1": True}, {}))
    monkeypatch.setattr(A, "json", A.json)
    line = 1.0 if hard_ok else -1.0
    monkeypatch.setattr(A, "hard", lambda a: {"10": {"growth_minus_1": 0.0, "mass": 0.0, "momentum": 0.0,
                                                    "uniform": 0.0, "line": line}})
    monkeypatch.setattr(A, "cells", lambda cut, workers=None: cells_val)
    d = tempfile.mkdtemp()
    try:
        out = os.path.join(d, "a1.json")
        assert A.main([out, "--dcode", "x"]) == 0
        return json.load(open(out))["summary"]
    finally:
        shutil.rmtree(d)


def test_summary_and_stops(monkeypatch):
    s = _run_main(monkeypatch, _fake_cells())
    assert s["word"] == "成立" and s["counts"] == [12, 0, 0] and not any(s["stops"].values())
    s = _run_main(monkeypatch, _fake_cells(), hard_ok=False)                                   # (i)
    assert s["word"] == "成立しない" and s["stops"]["(i) 堅い行"]
    s = _run_main(monkeypatch, _fake_cells(lambda k: "外れ" if k == "10_L_0" else "当たり"))   # (ii): a = 0 hits 5 < 6
    assert s["stops"]["(ii) a = 0 の当たりが等分 8 個より少ない"] and s["word"] == "成立しない"
    s = _run_main(monkeypatch, _fake_cells(lambda k: "読めない（位相で散る）" if k == "10_S_2/3" else "当たり"))  # (iii)
    assert s["stops"]["(iii) a = 2/3 で「読めない（位相で散る）」"] and s["word"] == "成立しない"
    s = _run_main(monkeypatch, _fake_cells(cnt=8.5))                                            # (iv)
    assert s["stops"]["(iv) 小区間の数の平均 > 8"] and s["word"] == "成立しない"
    s = _run_main(monkeypatch, _fake_cells(cnt=8.0))                                            # 8 is inside
    assert not s["stops"]["(iv) 小区間の数の平均 > 8"]


def test_g4_counts_match_d():
    ok, info = A.tools(full=False, dcode=None)
    assert ok["G4"] and [round(x, 2) for x in info["G4"]["got"]["1000"]] == [4.75, 4.12, 3.81, 3.62]


def test_tools_restore_sys_path():
    """G3 loads D's files, which put the design checkout on sys.path lazily: restored after all the D calls."""
    import sys
    before = list(sys.path)
    d = os.environ.get("A1_DCODE", "")                       # D's design/checks at e2e87d7 / 2148774, if given
    if d and os.path.isdir(d):
        ok, info = A.tools(full=False, dcode=d)
        assert ok["G3"] and info["G3"]["max_diff"] == 0.0
    else:
        A.tools(full=False, dcode=None)
    assert sys.path == before


def test_main_reduced_real(monkeypatch):
    """main to the record file with the real cells / hard rows on a reduced setting (1 cell, 4 coarse step sizes, 1 ratio)."""
    monkeypatch.setenv("A1_WORKERS", "1")
    monkeypatch.setattr(A, "tools", lambda full=True, dcode=None: ({"G1": True}, {}))
    monkeypatch.setattr(BC, "RATIOS", (10.0,))
    monkeypatch.setattr(BC, "CELLS", (("S", 0.0),))
    monkeypatch.setattr(BC, "CS", (0.5, 0.25, 0.125, 0.0625))          # 4 step sizes: 2 ratios (coarse: quick)
    real_hard = A.hard
    monkeypatch.setattr(A, "hard", lambda a: real_hard(a, ratios=(10.0,)))
    d = tempfile.mkdtemp()
    try:
        out = os.path.join(d, "a1.json")
        assert A.main([out, "--dcode", "x"]) == 0
        rec = json.load(open(out))
        assert set(rec["cells"]) == {"10_S_0"} and rec["summary"]["counts"] == [sum(v["word"] == "当たり" for v in rec["cells"].values()), *rec["summary"]["counts"][1:]]
        assert rec["cells"]["10_S_0"]["subintervals"] and "global_pressure" in rec["cost"]["10_S_0"]["0.25"]
    finally:
        shutil.rmtree(d)


def test_coef_a1_against_exact_and_coef():
    """coef_a1 = band_c1.coef where coef has no cancellation; = the mpmath value (same mass budget) on the cases that
    fell (rho 1e6, short sub-intervals) to 1e-8; finite as F_in -> 0."""
    B = BC.Band(BC.N, 10.0, BC.A23, 0.25)
    m0, m1, F = B.m[0], B.m[1], B.flux(0)
    Fin = B.Sup @ F
    W0, X0 = BC.coef(m0, m1, Fin, F)
    W1, X1 = A.coef_a1(m0, m1, Fin, F)
    pos = Fin > 0
    assert np.max(np.abs(W1 - W0) / np.abs(W0)) < 1e-13 and np.max(np.abs(X1[pos] - X0[pos]) / np.abs(X0[pos])) < 1e-12
    m0, Fin, Fout = np.array([9.766e-4]), np.array([9.766e-16]), np.array([9.766e-10])     # C's CV (draining)
    W, X = A.coef_a1(m0, m0 * (1 + (Fin - Fout) / m0), Fin, Fout)
    We, Xe = A.coef_exact(m0, m0, Fin, Fout)
    assert np.isfinite(X).all() and abs(X[0] / Xe[0] - 1) < 1e-8 and abs(X[0] - 1 / (2 * m0[0])) / X[0] < 1e-3
    m0, Fin, Fout = np.array([9.75e-4]), np.array([6.37e-7]), np.array([6.37e-11])           # filling, b << f
    W, X = A.coef_a1(m0, m0, Fin, Fout)
    We, Xe = A.coef_exact(m0, m0, Fin, Fout)
    assert abs(X[0] / Xe[0] - 1) < 1e-8


def test_stop_rules_edges(monkeypatch):
    """(iv) reads the max over cells and steps; one a = 2/3 miss alone makes 成立しない without a stop; the tools
    failing stops main before the cells; the cost formula."""
    cs = _fake_cells()
    cs["1000_L_2/3"]["subintervals"]["0.25"] = 8.01
    assert _run_main(monkeypatch, cs)["stops"]["(iv) 小区間の数の平均 > 8"]
    s = _run_main(monkeypatch, _fake_cells(lambda k: "外れ" if k == "1000_L_2/3" else "当たり"))
    assert s["word"] == "成立しない" and not any(s["stops"].values()) and s["counts"] == [11, 0, 1]
    monkeypatch.setattr(A, "tools", lambda full=True, dcode=None: ({"G1": False}, {}))
    called = []
    monkeypatch.setattr(A, "cells", lambda cut, workers=None: called.append(1) or {})
    d = tempfile.mkdtemp()
    try:
        assert A.main([os.path.join(d, "o.json"), "--dcode", "x"]) == 1 and not called
    finally:
        shutil.rmtree(d)


def test_hard_ok_line():
    """hard_ok reads quantity <= line (x 1.0, as band_c2's Ploc rows: E 7676608016); 10 x the line fails."""
    row = {"growth_minus_1": 0.0, "mass": 0.0, "momentum": 0.0, "uniform": 1e-9, "line": 1e-9}
    assert A.hard_ok({"x": row}) and not A.hard_ok({"x": dict(row, uniform=1.0000001e-9)})
    assert not A.hard_ok({"x": dict(row, momentum=1e-8)})
