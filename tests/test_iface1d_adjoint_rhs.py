"""prototypes/iface1d/adjoint_rhs.py: the right-side correction (D's #518 70), its tool rows and readings; mutants."""

from __future__ import annotations

import json
import os
import tempfile
import types

import numpy as np
import pytest

from prototypes.iface1d import adjoint as A
from prototypes.iface1d import adjoint_rhs as R


def check_formula():
    assert abs(A.b2(0.5) + 1 / 12) < 1e-15 and A.b3(0.5) == 0.0 and abs(A.b3(0.25) - 3 / 64) < 1e-15
    assert A.jumps(144, (0.3, 0.3), 1.0, 3) == [0.0, 0.0]
    n, ph, r = 144, (0.3, 0.7), 10.0
    J2, J3 = A.jumps(n, ph, r, 2), A.jumps(n, ph, r, 3)
    g1, g2, a1, a2, x1, x2 = A.geometry(n, ph)
    h = 1.0 / n
    want = 0.5 * h * h * (a1 * a1 - a1 + 1 / 6) * (1 / r - 1) * A.W * __import__("math").cos(A.W * x1)
    assert abs(J2[0] - want) < 1e-18
    assert abs((J3[0] - J2[0]) - (-(h ** 3 / 3) * a1 * (a1 - 0.5) * (a1 - 1) * (1 / r - 1)
                                   * (-A.W * A.W * __import__("math").sin(A.W * x1)))) < 1e-18
    assert J3[1] * J3[0] != 0 and A.jumps(n, (0.5, 0.5), r, 2) == A.jumps(n, (0.5, 0.5), r, 3)
    gam = A.correction(n, ph, r, 3)
    assert gam[g1] == -J3[0] and gam[g2] == -J3[1] and (gam != 0).sum() == 2
    assert not A.correction(n, ph, r, 0).any()
    c0, c3 = R.c_measured(272, (0.3, 0.7), 10.0), R.c_measured(272, (0.3, 0.7), 10.0, corr=3)
    assert abs(c3) < 1e-2 * abs(c0), (c0, c3)                               # the correction removes the constant
    assert R.t_v()["ok"]
    for d in (1.2e-4, -1.2e-4):                                             # the tolerance is 1e-4
        assert not R.t_v({ph: v + d for ph, v in R.D_T1.items()})["ok"], d


def _rec(order=(4.0, 4.0), edge=(2.0, 2.0), under=False, res=1e-12):
    rec = {}
    for a in A.SPEC_PHASES:
        for r in A.SPEC_RATIOS:
            rows = {"Q1c|内部|Linf": {"order": list(order), "under_floor": under},
                    "Q1c|際セル|Linf": {"order": list(edge), "under_floor": False},
                    "c|Linf": {"err": [1e-4, 1e-4 * (144 / 784) ** 4], "order": [4.0, 4.0], "under_floor": False}}
            rec[(a, r)] = {"rows": rows, "res_max": res, "n": [144, 784]}
    return rec


def check_readings():
    rec = _rec()
    assert R.read_slopes(rec, "Q1c|内部|Linf", lambda v: v >= 3.5) == "当たり"
    rec[(1 / 4, 10.0)]["rows"]["Q1c|内部|Linf"]["order"] = [3.49, 4.0]
    assert R.read_slopes(rec, "Q1c|内部|Linf", lambda v: v >= 3.5) == "外れ"
    assert R.read_slopes(_rec(under=True), "Q1c|内部|Linf", lambda v: v >= 3.5) == "読めない"
    assert R.read_slopes(_rec(edge=(2.4, 2.0)), "Q1c|際セル|Linf", lambda v: 1.65 <= v <= 2.35) == "外れ"
    assert R.read_slopes(_rec(edge=(1.6, 2.0)), "Q1c|際セル|Linf", lambda v: 1.65 <= v <= 2.35) == "外れ"
    cs, w = R.read_c_slope(_rec())
    assert w == "当たり" and abs(min(cs.values()) - 4.0) < 1e-12 and len(cs) == 16      # ratio 1 skipped
    rec = _rec()
    rec[(1 / 8, 1e3)]["rows"]["c|Linf"]["err"] = [1e-4, 1e-4 * (144 / 784) ** 3.59]
    assert R.read_c_slope(rec)[1] == "外れ"
    rec = _rec()                                     # C: a series that lands on the floor gives a false slope
    rec[(3 / 8, 0.1)]["rows"]["c|Linf"].update(err=[1e-4, 1e-10], under_floor=True)
    assert R.read_c_slope(rec)[1] == "読めない"
    rec[(3 / 8, 0.1)]["rows"]["c|Linf"].update(err=[1e-4, 3e-9], under_floor=True)   # slope 6.1 on the floor
    assert R.read_c_slope(rec)[1] == "読めない"
    rec[(3 / 8, 0.1)]["rows"]["c|Linf"]["under_floor"] = False
    assert R.read_c_slope(rec)[1] == "当たり"
    rec = _rec()
    rec[(1 / 8, 1.0)]["rows"]["c|Linf"]["under_floor"] = True                       # ratio 1 (c = 0) is not read
    assert R.read_c_slope(rec)[1] == "当たり"
    assert R.read_v1({"x": [1.1, 1.0009]}) == "当たり" and R.read_v1({"x": [1.0, 1.0011]}) == "外れ"
    assert R.read_v1({"x": [1.0, 1.0], "y": [1.0, 0.9989]}) == "外れ"
    rec = _rec()
    rec[(1 / 8, 1e3)]["res_max"] = 1e-9
    rec[(1 / 8, 10.0)]["res_max"] = 1e-9
    assert set(R.readable(rec)) == set(rec)                                  # 1e-9 <= 1e-7 (1e3) and <= 1e-9 (10)
    rec[(1 / 8, 10.0)]["res_max"] = 1.1e-9
    rec[(1 / 4, 1e3)]["res_max"] = 1.1e-7
    rec[(1 / 4, 0.1)]["res_max"] = 1.1e-10
    assert set(R.readable(rec)) == set(rec) - {(1 / 8, 10.0), (1 / 4, 1e3), (1 / 4, 0.1)}
    assert set(R.readable(rec, False)) == set(rec) - {(1 / 8, 10.0), (1 / 8, 1e3), (1 / 4, 1e3), (1 / 4, 0.1)}
    assert R.t_vi()["ok"]


def check_stop():
    fd, p = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        assert R.main([p, "--tools"] if R.SPEC_V14_FIXED else [p]) == 0 if R.SPEC_V14_FIXED else R.main([p]) == 1
        if not R.SPEC_V14_FIXED:
            rec = json.load(open(p, encoding="utf-8"))
            assert rec["words"] == {"all": "読まない（版 1.4 待ち）"} and rec["tools"]["v"]["ok"] and rec["tools"]["iv"]["ok"]
    finally:
        os.remove(p)


def check_t4():
    t = R.t4_i()
    assert t["ok"] and all(abs(v - 3) < 0.05 for v in t["slopes"]["all"]) and all(abs(v - 4) < 0.05 for v in t["slopes"]["inner"])
    t = R.t4_ii()
    assert t["ok"] and len(t["slopes"]) == 16
    ok = {"a|Q1a|Linf": [3.0, 3.0], "a|Q1c|Linf": [4.0, 4.0]}
    assert R.t4_ii_ok(ok)
    for k, v in (("a|Q1a|Linf", [3.0, 3.2]), ("a|Q1a|Linf", [4.0, 4.0]), ("a|Q1c|Linf", [3.0, 3.0]), ("a|Q1c|Linf", [4.0, 3.85])):
        assert not R.t4_ii_ok(dict(ok, **{k: v})), (k, v)


def test_t4():
    check_t4()


def _fake_case(r, res):
    rows = {}
    for reg in ("際セル", "近傍", "全", "内部"):
        for nm in ("Linf", "L2v13"):
            rows["Q1c|%s|%s" % (reg, nm)] = {"order": [4.0, 4.0] if reg == "内部" else [2.0, 2.0], "under_floor": False}
    for name in ("du", "sigma"):
        for kind in ("flux", "post"):
            for sd in ("+", "-"):
                for reg in ("際セル", "近傍"):
                    for nm in ("Linf", "L2v13"):
                        rows["%s_%s|%s|%s|%s" % (name, kind, sd, reg, nm)] = {"order": [2.0, 2.0], "under_floor": False}
    for k in ("jump_u", "jump_sigma", "sigma_err_plus", "sigma_err_minus"):
        rows["R3|%s|Linf" % k] = {"order": [2.0, 2.0], "under_floor": False}
    rows["c|Linf"] = {"err": [1e-4, 1e-4 * (144 / 784) ** 4], "order": [4.0, 4.0], "under_floor": False}
    return {"n": [144, 784], "res_max": res, "rows": rows}


def _fake_tvii(ok=True):
    v = {"plain": [1.0] * 3, "bit_equal": True, "slopes": [[4.0, 4.0]] * 4, "spread": [0.8, 2.7], "unread": True}
    g = dict(v, spread=[0.03, 0.02], unread=False)
    return {"0.5_1000": v, "0.5_10": g, "zero": {"spread": [0.0, 0.0], "unread": False}, "ok": ok}


def run_main_fake(res_of_r, tvi_ok=True, tvii_ok=True, round_cases=()):
    """E #557 7454495920: main with fake cases / structure / tools; returns (rc, record). round_cases: (a, r) whose
    interior rows are 読めない（丸め） (E #557 7455772253)."""
    G = R.main.__globals__                                # the module whose main runs (also a mutant's)
    saved_G = {k: G[k] for k in ("t_iv", "t_v", "t4_i", "t4_ii", "t_vi", "v1_rows", "t_round")}
    seen = []
    saved_A = {k: getattr(A, k) for k in ("gate_row", "t1_row", "tools_v13", "read_case_spec", "structure")}
    st = {"D1": 1e-16, "D2_re": 0.0, "D3": 0.0, "D5_BE": 1.0, "D5_TR": 1.0, "D5_BE_pow": 1.0, "D5_TR_pow": 1.0,
          "v13": {"D1": 1e-16, "path": "eig", "pow": 1.0}}
    G.update({"t_iv": lambda: {"ok": True}, "t_v": lambda: {"ok": True, "ratio": {"x": 1.0}},
              "t4_i": lambda: {"ok": True}, "t4_ii": lambda: {"ok": True},
              "t_vi": (G["t_vi"] if tvi_ok else (lambda: {"ok": False})), "v1_rows": lambda: {"x": [1.0005, 1.0001]},
              "t_round": lambda: _fake_tvii(tvii_ok)})
    A.gate_row = lambda: {"status": "OK", "class": "CCD", "record": {}}
    A.t1_row = lambda: {"ok": True, "slope": 2.0}
    A.tools_v13 = lambda: {"ok": True}
    def fake_case(a, r, corr=0, rounding=False, refine_ratios=()):
        seen.append((rounding, tuple(refine_ratios)))
        c = _fake_case(r, res_of_r(r))
        if (a, r) in round_cases:
            for nm in ("Linf", "L2v13"):
                c["rows"]["Q1c|内部|%s" % nm]["round_unread"] = True
        return c
    A.read_case_spec = fake_case
    A.structure = lambda n, ph, r: dict(st)
    fd, p = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        rc = R.main([p])
        rec = json.load(open(p, encoding="utf-8"))
        rec["_seen"] = seen
    finally:
        os.remove(p)
        G.update(saved_G)
        for k, v in saved_A.items():
            setattr(A, k, v)
    return rc, rec


def check_main_wiring():
    gate = {1e3: 5e-8, 10.0: 5e-10}                          # on the scaled gate (1e-7, 1e-9), off the 1e-10 one
    rc, rec = run_main_fake(lambda r: gate.get(r, 1e-12))
    w = rec["words"]["v1.3"]
    assert rc == 0 and "残差" not in w and w["M2"] == "界面の近く 2 次以上", w
    assert len(rec["c_slopes"]) == 16                          # the ratios 1e3 and 10 are read (V2 over 4 x 4)
    rc, rec = run_main_fake(lambda r: {1e3: 2e-7}.get(r, 1e-12))   # off the scaled gate: not read
    assert rc == 0 and rec["words"]["v1.3"].get("残差") == "読めない（残差）" and len(rec["c_slopes"]) == 12
    rc, rec = run_main_fake(lambda r: 1e-12, tvi_ok=False)          # (vi) failing stops the run
    assert rc == 1 and rec["words"] == {"all": "読まない（道具の行）"}
    # the re-measure (F 7455733487, E 7455772253)
    rc, rec = run_main_fake(lambda r: 1e-12, tvii_ok=False)         # (vii) failing stops the run
    assert rc == 1 and rec["words"] == {"all": "読まない（道具の行）"} and rec["tools"]["vii"]["ok"] is False
    rc, rec = run_main_fake(lambda r: 1e-12)
    assert rc == 0 and set(rec["_seen"]) == {(True, (1e3,))} and "numpy" in rec["env"]
    assert rec["words"]["v1.3"]["M1"] == "内部 3.8 以上" and rec["pred_read"]["V3"] == "当たり"
    rc, rec = run_main_fake(lambda r: 1e-12, round_cases=((0.5, 1e3),))   # one case not reproduced: not read
    assert rec["words"]["v1.3"]["M1"] == "確かめられない（丸め）" and rec["pred_read"]["V3"] == "確かめられない（丸め）"
    assert rec["pred_read"]["際"] == "当たり"


def check_round():
    """E #557 7455772253 (A1, A2): the row perturbation, the slopes' spread line 0.2, either floor stops."""
    L = np.array([[2e9, 1e-160, 0.0], [0.0, 3.0, -1.0], [5.0, 0.0, 0.0]])
    d = A.mat_add_row(L, np.random.default_rng(0), 1e-16)
    assert np.all(d[L == 0] == 0) and np.all(d[L != 0] != 0)
    assert abs(d[0, 1]) > 1e-9                                 # absolute (row max x 1e-16), not relative to 1e-160
    assert np.all(np.abs(d) <= 1e-16 * np.abs(L).max(axis=1, keepdims=True) * 10)
    assert np.all(A.mat_add_row(L, np.random.default_rng(0), 0.0) == 0)
    K = ("Q1c", "内部")

    def fake(delta):
        def eog(n, a, r, perturb=None, mode="adjoint", corr=0, consts=None, mat_rng=None, refine=0, mat_eps=None):
            p = 4.0 if mat_rng is None else 4.0 + delta
            if mat_rng is not None:
                mat_rng.standard_normal(1)
            return {"res": 0.0, K: (n ** -p, None, None)}
        return eog
    saved = A.errors_one_grid
    try:
        for delta, want in ((0.25, True), (0.15, False), (-0.25, True), (0.0, False)):
            A.errors_one_grid = fake(delta)
            rr = A.round_rep(0.5, 1e3, ns=[528, 656, 784])["Q1c|内部|Linf"]
            assert rr["unread"] is want and abs(max(rr["spread"]) - abs(delta)) < 1e-9, (delta, rr)
    finally:
        A.errors_one_grid = saved
    rows = [(0.5, 1e3, {"order": [4.0, 4.0], "under_floor": False, "round_unread": True}),
            (0.25, 10.0, {"order": [4.0, 4.0], "under_floor": False})]
    assert A.word_line(rows, 3.8) == "unread_round"
    rows[0][2]["under_floor"] = True
    assert A.word_line(rows, 3.8) == "unread"                    # the value floor first
    rec = _rec()
    for c in rec.values():
        c["rows"]["c|Linf"]["round_unread"] = False
    k = next(iter(k for k in rec if k[1] != 1.0))
    rec[k]["rows"]["Q1c|内部|Linf"]["round_unread"] = True
    rec[k]["rows"]["c|Linf"]["round_unread"] = True
    assert R.read_slopes(rec, "Q1c|内部|Linf", lambda v: v >= 3.5) == "確かめられない（丸め）"
    assert R.read_c_slope(rec)[1] == "確かめられない（丸め）"


def check_t_round():
    """(vii) with the real solver (BLAS threads as the run: the bit check needs 1), then its ok-rule on fakes."""
    t = R.t_round()
    assert t["0.5_1000"]["unread"] and not t["0.5_10"]["unread"] and t["zero"]["spread"] == [0.0, 0.0]
    saved = A.round_rep
    try:
        A.round_rep = lambda a, r, corr=0, ns=None, plain=None, eps=None, **kw: {"Q1c|内部|Linf": {
            "slopes": [], "spread": [0.0, 0.0], "unread": False}}               # the violation not caught
        assert R.t_round()["ok"] is False
    finally:
        A.round_rep = saved
    return t


def test_t_round():
    import os
    t = check_t_round()
    if os.environ.get("OPENBLAS_NUM_THREADS") == "1" or os.environ.get("OMP_NUM_THREADS") == "1":
        assert t["ok"] and t["0.5_1000"]["bit_equal"] and t["0.5_10"]["bit_equal"]


def test_round():
    check_round()


def test_round_real_small():
    """The real solver on small grids (known answers): ratio 10 reproduces its slopes; zero perturbation: spread 0."""
    ns = [144, 272, 400]
    rr = A.round_rep(0.5, 10.0, R.CORR, ns)["Q1c|内部|Linf"]
    assert not rr["unread"] and max(rr["spread"]) < 0.05, rr
    z = A.round_rep(0.5, 1e3, R.CORR, ns, eps=0.0)["Q1c|内部|Linf"]
    assert z["spread"] == [0.0, 0.0]


def test_round_constants():
    assert A.MAT_EPS == 1e-16 and A.ROUND_DRAWS == 3 and A.ROUND_LINE == 0.2 and R.ROUNDING is True
    assert R.REFINE_RATIOS == (1e3,) and set(R.REC_707F) == {(0.5, 1e3), (0.5, 10.0)}


def test_main_wiring():
    check_main_wiring()


def test_formula():
    check_formula()


def test_readings():
    check_readings()


def test_stop_until_v14():
    check_stop()


def test_spec_v14_constants():
    """E v1.4 (#145 7454087004): fixed, the interior-mean constant, the scaled residual gate."""
    assert R.SPEC_V14_FIXED is True and R.CONST_ROW == "Q1c" and R.RES_SCALED is True
    assert A.res_line(1e3, True) == pytest.approx(1e-7) and A.res_line(1e-3, True) == 1e-10 and A.res_line(1e3) == 1e-10


def test_pred_fields():
    assert all(set(v) == {"D", "A"} for v in R.PRED.values()) and "9150f17" in R.PRED_SOURCE


MUTANTS = [
    (A, "jump sign", "    for a, x, jb in ((a1, x1, 1.0 / r - 1.0), (a2, x2, 1.0 - 1.0 / r)):",
     "    for a, x, jb in ((a1, x1, 1.0 - 1.0 / r), (a2, x2, 1.0 / r - 1.0)):"),
    (A, "h3 coefficient 1/3 -> 1/6", "            J -= (h ** 3 / 3.0) * b3(a)", "            J -= (h ** 3 / 6.0) * b3(a)"),
    (A, "h3 sign", "            J -= (h ** 3 / 3.0) * b3(a)", "            J += (h ** 3 / 3.0) * b3(a)"),
    (A, "B3 form", "    return a * (a - 0.5) * (a - 1.0)", "    return a * (a - 0.5)"),
    (A, "B2 form", "    return a * a - a + 1.0 / 6.0", "    return a * a - a"),
    (A, "gamma sign", "        gam[g1], gam[g2] = -J1, -J2", "        gam[g1], gam[g2] = J1, J2"),
    (A, "c mask 10 -> 0", "    return float(np.mean(d[df > 10]))", "    return float(np.mean(d[df > 0]))"),
    (R, "D T1 tolerance", "abs(vals[\"%g,%g\" % ph] - v) <= 1e-4", "abs(vals[\"%g,%g\" % ph] - v) <= 1e-2"),
    (R, "floor ignored", "    if any(x is None or x[\"under_floor\"] or", "    if any(x is None or"),
    (R, "V3 skip ratios", "    rows = [c[\"rows\"].get(key) for (a, r), c in rec.items() if r not in ratios_skip]",
     "    rows = [c[\"rows\"].get(key) for (a, r), c in rec.items() if r not in (10.0,)]"),
    (R, "V2 line", "    return out, (\"当たり\" if all(v >= 3.6 for v in out.values()) else \"外れ\")",
     "    return out, (\"当たり\" if all(v >= 3.5 for v in out.values()) else \"外れ\")"),
    (R, "V2 floor ignored", "    if under:\n        return out, \"読めない\"", "    if False:\n        return out, \"読めない\""),
    (R, "V2 ratio 1 kept", "        if r == 1.0:\n            continue\n        row = c", "        row = c"),
    (R, "V1 finest only", "    return \"当たり\" if all(abs(v[-1] - 1) <= tol for v in rows.values()) else \"外れ\"",
     "    return \"当たり\" if any(abs(v[-1] - 1) <= tol for v in rows.values()) else \"外れ\""),
    (R, "V1 tol", "def read_v1(rows, tol=1e-3):", "def read_v1(rows, tol=2e-3):"),
    (A, "make_words gate unscaled", "    if any(c[\"res_max\"] > res_line(k[1], res_scaled) for k, c in rec.items()):",
     "    if any(c[\"res_max\"] > res_line(k[1], False) for k, c in rec.items()):"),
    (R, "t_vi ignored in ok", "t4[\"ok\"] and tvi[\"ok\"] and tvii", "t4[\"ok\"] and tvii"),
    (R, "words use RES_SCALED false", "A.make_words_spec(cases, tools, \"L2v13\", CONST_ROW, RES_SCALED)",
     "A.make_words_spec(cases, tools, \"L2v13\", CONST_ROW, False)"),
    (R, "rd readable false", "    rd = readable(cases, RES_SCALED)", "    rd = readable(cases, False)"),
    (R, "gate not scaled", "if c[\"res_max\"] <= A.res_line(k[1], scaled)}", "if c[\"res_max\"] <= A.res_line(k[1], False)}"),
    (A, "gate formula", "    return 1e-10 * max(1.0, r) if scaled else 1e-10", "    return 1e-10 * max(0.1, r) if scaled else 1e-10"),
    (R, "T4 inner mean as every mean", "        vals[\"inner\"].append(np.abs((e - e[inner].mean())[inner]).max())",
     "        vals[\"inner\"].append(np.abs((e - e.mean())[inner]).max())"),
    (R, "T4 (i) bump dropped", "        e = h ** 4 * T4_G(x) + h * h * np.sum(", "        e = h ** 4 * T4_G(x) + 0 * h * h * np.sum("),
    (R, "T4 (ii) range", "(2.9 <= v <= 3.1) if \"|Q1a|\" in k else (3.9 <= v <= 4.1)", "(2.9 <= v <= 4.1)"),
    (A, "round line 0.2 -> 0.3", "\"unread\": bool(max(sp) > ROUND_LINE)}", "\"unread\": bool(max(sp) > 0.3)}"),
    (A, "round only the worst pair", "\"unread\": bool(max(sp) > ROUND_LINE)}", "\"unread\": bool(min(sp) > ROUND_LINE)}"),
    (A, "round relative perturbation", "    return eps * np.abs(L).max(axis=1, keepdims=True) * rng.standard_normal(L.shape) * (L != 0)",
     "    return eps * np.abs(L) * rng.standard_normal(L.shape) * (L != 0)"),
    (A, "round ignored in word_line", "    if any(x[2].get(\"round_unread\") for x in sel):", "    if False:"),
    (A, "M1 round word dropped", "\"確かめられない（丸め）\" if \"unread_round\" in m1 else", ""),
    (R, "V3 round ignored", "    if any(x.get(\"round_unread\") for x in rows):", "    if False:"),
    (R, "V2 round ignored", "        rnd = rnd or bool(row.get(\"round_unread\"))", "        rnd = False"),
    (R, "vii ignored in ok", "tvi[\"ok\"] and tvii[\"ok\"])", "tvi[\"ok\"])"),
    (R, "no rounding in the cases", "A.read_case_spec(a, r, corr=CORR, rounding=ROUNDING,", "A.read_case_spec(a, r, corr=CORR, rounding=False,"),
    (R, "t_round (a) dropped", "    out[\"ok\"] = bool(v[\"unread\"] and not g[\"unread\"]", "    out[\"ok\"] = bool(not g[\"unread\"]"),
    (A, "Q1c as every mean", "           \"Q1c\": {\"err\": uh - u - (uh - u)[inner].mean(),", "           \"Q1c\": {\"err\": uh - u - (uh - u).mean(),"),
]


@pytest.mark.parametrize("mod,name,old,new", MUTANTS, ids=[m[1] for m in MUTANTS])
def test_mutants_fail(mod, name, old, new, monkeypatch):
    src = open(mod.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mut = types.ModuleType("mut")
    mut.__file__ = mod.__file__
    exec(compile(src.replace(old, new), "mut", "exec"), mut.__dict__)
    names = (("b2", "b3", "jumps", "correction", "c_error", "quantities", "res_line", "make_words_spec", "word_line",
              "round_rep", "mat_add_row") if mod is A else
             ("c_measured", "c_formula", "t_iv", "t_v", "t4_i", "t4_ii", "t4_ii_ok", "t_vi", "read_v1", "read_slopes", "read_c_slope", "readable", "main", "t_round"))
    for k in names:
        monkeypatch.setattr(mod, k, getattr(mut, k))
    if mod is R:
        monkeypatch.setattr(mut, "A", A)
    else:
        for k in names:
            monkeypatch.setattr(R.A, k, getattr(mut, k))
    failed = False
    for fn in (check_formula, check_readings, check_stop, check_t4, check_main_wiring, check_round, check_t_round):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name
