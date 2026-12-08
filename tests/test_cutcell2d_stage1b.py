"""#145 G6 plan A' stage 1b (prototypes/cutcell2d/stage1b.py): E's reading spec v2D-1b-1.0."""

from __future__ import annotations

import json
import os
import re
import tempfile
import types

import numpy as np
import pytest

from prototypes.cutcell2d import model as Mo
from prototypes.cutcell2d import stage1 as S1
from prototypes.cutcell2d import stage1b as B


def test_constants_and_pred():
    assert (B.FAR, B.LINE_INT, B.RK_LINE, B.RES_FRAC, B.ALT_RTOL) == (0.25, 3.8, 1e-12, 0.1, 1e-10)
    assert B.T1_LINES == (3.8, (1.8, 2.2), 1e-12) and B.T2_BAND == (0.9e-3, 1.1e-3)
    assert B.T3_LINES == (1e-12, -1e-10, 1e-12, 1 + 1e-10) and B.MAX_FAIL_FRACTION == 0.25
    assert B.T7_TOL == 1e-8 and B.TOOL_ROWS == ("T1", "T2", "T3", "T4", "T5", "T6", "T7")
    assert B.ALT_SLOPE_TOL == 0.2 and B.T6_FRAC == 0.1 and B.T4_TOL == 1e-12
    from prototypes.cutcell2d import tline as TL
    assert TL.GMRES_RTOL == 1e-12 and TL.GMRES_MAXITER == 20 and TL.GMRES_RESTART == 100


def check_measures():
    """E #575 7459232254 3 and minor: the sum ratio (sign, normalisation), the subtracted amount, [遠]'s range, the
    T6 rule, the unread reasons."""
    f = np.array([1.0, -1.0, 2.0, -2.0])
    assert B.rk_ratio(f) == 0.0
    g = f + np.array([0.0, 0.0, 0.0, -0.6])                  # the sum negative: |sum| is read
    assert abs(B.rk_ratio(g) - 0.6 / 6.6) < 1e-15 and B.rk_ratio(g) > 0
    assert abs(B.rk_ratio(10 * g) - B.rk_ratio(g)) < 1e-15   # normalised by sum |rhs|
    assert B.subtracted(np.array([1.0, 2.0, 3.0]), 3) == 2.0
    d = np.array([0.0, 0.2499, 0.25, 0.2501, 0.5])
    assert list(B.far_mask(d)) == [False, False, False, True, True]
    assert B.t6_ok({"a": (0.099, 1.0), "b": (0.0, 1e-9)}) and not B.t6_ok({"a": (0.101, 1.0)})
    for k, why in (("under_floor", "床"), ("solver_unread", "解き手"), ("res_unread", "残差"), ("iter_unread", "反復")):
        assert B.unread({k: True}) == why
    assert B.unread(None) == "欠け" and B.unread({}) is None


def _fake_one_grid(res=1e-14, flag=0, alt_mult=None, ns=(144, 272, 400, 528)):
    """A fake one_grid (the shape of the real one): Q1 errors n^-4 in 内部 / 遠 / 全, a residual, a GMRES flag; with
    rtol (the 1e-10 solve) the errors multiplied by alt_mult[n] (to move its slopes)."""
    def og(n, cfg, a, r, form, draws=0, seed=0, rtol=None):
        k = 1.0 if rtol is None or alt_mult is None else alt_mult.get(n, 1.0)
        e = {("Q1", reg): (float(n) ** -4 * k, float(n) ** -4 * k) for reg in ("内部", "遠", "全")}
        e.update({"res": res(n) if callable(res) else res, "rk": 1e-16, "subtracted": 0.0, "argmax_dist": 0.0,
                  "gmres": {"flag": flag(n) if callable(flag) else flag} if form == "M" else None,
                  "seconds": {}, "maxrss_mb": 0.0})
        if draws:
            return e, [dict(e) for _ in range(draws)]
        return e
    return og


def check_read_case_flags(monkeypatch):
    """(read_case's own module is patched: under a mutant it is the mutant's.) E #575: the flags read_case computes -- the residual rule on the three read grids and its direction, the
    1e-10 solve's slopes within 0.2 (M only), the cap (M only)."""
    qs = (9, 17, 25, 33)
    err = lambda n: float(n) ** -4                                                       # noqa: E731
    monkeypatch.setitem(B.read_case.__globals__, "one_grid", _fake_one_grid())
    c = B.read_case((1, 2), 0.25, 10.0, "M", qs)
    r = c["rows"]["Q1|内部|Linf"]
    assert not r["res_unread"] and not r["solver_unread"] and not r["iter_unread"] and not c["capped"]
    for n, bad in ((272, True), (528, True), (144, False)):            # the read grids are 272, 400, 528
        monkeypatch.setitem(B.read_case.__globals__, "one_grid", _fake_one_grid(res=lambda m, n=n: 0.11 * err(m) if m == n else 1e-14))
        assert B.read_case((1, 2), 0.25, 10.0, "M", qs)["rows"]["Q1|内部|Linf"]["res_unread"] is bad, n
    monkeypatch.setitem(B.read_case.__globals__, "one_grid", _fake_one_grid(res=lambda m: 0.09 * err(m)))   # under 1/10: read
    assert B.read_case((1, 2), 0.25, 10.0, "M", qs)["rows"]["Q1|内部|Linf"]["res_unread"] is False
    for bad in (float("nan"), float("inf")):                                         # C #145 7492583608: not read
        monkeypatch.setitem(B.read_case.__globals__, "one_grid", _fake_one_grid(res=lambda m, b=bad: b if m == 400 else 1e-14))
        assert B.read_case((1, 2), 0.25, 10.0, "M", qs)["rows"]["Q1|内部|Linf"]["res_unread"] is True, bad
    k = (528 / 400) ** 0.25                                                              # slope 0.25 lower at the end
    monkeypatch.setitem(B.read_case.__globals__, "one_grid", _fake_one_grid(alt_mult={528: k}))
    c = B.read_case((1, 2), 0.25, 10.0, "M", qs)
    assert c["rows"]["Q1|内部|Linf"]["solver_unread"] and c["rows"]["Q1|遠|Linf"]["solver_unread"]
    assert "solver_unread" not in c["rows"]["Q1|全|Linf"]                                 # only 内部 / 遠
    k = (528 / 400) ** 0.15
    monkeypatch.setitem(B.read_case.__globals__, "one_grid", _fake_one_grid(alt_mult={528: k}))
    assert B.read_case((1, 2), 0.25, 10.0, "M", qs)["rows"]["Q1|内部|Linf"]["solver_unread"] is False
    monkeypatch.setitem(B.read_case.__globals__, "one_grid", _fake_one_grid(alt_mult={528: (528 / 400) ** 0.25}))
    assert "solver_unread" not in B.read_case((1, 2), 0.25, 10.0, "C1", qs)["rows"]["Q1|内部|Linf"]   # C1: no alt
    monkeypatch.setitem(B.read_case.__globals__, "one_grid", _fake_one_grid(flag=lambda n: 1 if n == 400 else 0))
    c = B.read_case((1, 2), 0.25, 10.0, "M", qs)
    assert c["capped"] and c["rows"]["Q1|内部|Linf"]["iter_unread"]
    monkeypatch.setitem(B.read_case.__globals__, "one_grid", _fake_one_grid(flag=1))
    assert not B.read_case((1, 2), 0.25, 10.0, "C1", qs)["capped"]                      # C1: direct, no cap


def test_read_case_flags(monkeypatch):
    check_read_case_flags(monkeypatch)


def test_measures():
    check_measures()
    a = {k: v["A"] for k, v in B.PRED.items()}
    assert all(set(v) == {"D", "A"} for v in B.PRED.values())
    assert "LINE_INT = %g" % B.LINE_INT in a["i"] and "RK_LINE = %g" % B.RK_LINE in a["ii"]
    assert "FAR = %g" % B.FAR in a["iii"] and "LINE_INT = %g" % B.LINE_INT in a["iii"]
    nums = sorted(float(x) for x in re.findall(r"(-?\d+e-\d+)", a["iv"]))
    assert nums == sorted([B.T3_LINES[1], B.T3_LINES[0], B.T3_LINES[2], 1e-10]) and B.T3_LINES[3] == 1 + 1e-10


def test_source_matches_the_integral():
    """The point source x |cell| agrees with stage 1's flux integral on uncut cells to O(h^2) (known answer)."""
    g = S1.geo((1, 2), 0.25, 10.0)
    ex = Mo.Exact(g)
    errs = []
    for n in (32, 64):
        m = Mo.Mesh(n, g)
        _, f = Mo.exact_fluxes(m, ex)
        f1 = B.rhs_1b(m, g, ex, f)
        unc = np.array([not c["cut"] for c in m.cells])
        cut = ~unc
        assert np.array_equal(f1[cut], f[cut])                                   # cut sub-cells keep stage 1's
        errs.append(float(np.abs(f1[unc] - f[unc]).max() / np.abs(f[unc]).max()))
    assert errs[0] < 0.02 and 1.9 <= np.log2(errs[0] / errs[1]) <= 2.1                # measured 0.0094, slope 2.01


def _case(order, under=False, rk=1e-15, far=None):
    rows = {"Q1|内部|Linf": {"order": list(order), "under_floor": under},
            "Q1|内部|L2v13": {"order": list(order), "under_floor": None},
            "Q1|遠|Linf": {"order": list(far if far else order), "under_floor": under}}
    return {"rows": rows, "rk": [rk] * 4, "subtracted": [0.0] * 4, "rk_slope": 2.0, "argmax_dist": [0.0] * 4}


def check_words():
    ok = {"a": _case((3.9, 4.0)), "b": _case((3.8, 3.81))}
    assert B.word_i(ok, {}, None)["word"] == "戻る"
    assert B.word_i(dict(ok, c=_case((3.79, 4.0))), {}, None)["word"] == "戻らない"
    assert B.word_i(dict(ok, c=_case((4.0, 4.0), under=True)), {}, None)["word"] == "確かめられない（床）"
    assert B.word_ii(ok)["word"] == "当たり"
    assert B.word_ii(dict(ok, c=_case((4, 4), rk=1.1e-12)))["word"] == "外れ"
    assert B.word_ii(dict(ok, c=_case((4, 4), rk=0.9e-12)))["word"] == "当たり"
    assert B.word_iii(ok)["word"] == "低次は [遠] に伝わらない"
    assert B.word_iii(dict(ok, c=_case((4, 4), far=(3.7, 4.0))))["word"] == "低次は全体に伝わる"
    assert B.word_iii(dict(ok, c=_case((4, 4), under=True)))["word"] == "確かめられない（床）"
    c = _case((4.0, 4.0))
    c["rows"]["Q1|内部|Linf"]["solver_unread"] = True
    assert B.word_i(dict(ok, c=c), {}, None)["word"] == "確かめられない（解き手）"
    c = _case((4.0, 4.0))
    c["rows"]["Q1|遠|Linf"]["res_unread"] = True
    assert B.word_iii(dict(ok, c=c))["word"] == "確かめられない（残差）"
    s = {"sym": 1e-13, "min_eig": -1e-11, "null": 1, "colsum": 1e-13, "step": 1.0}
    assert B.structure_ok(s)
    for k, v in (("sym", 2e-12), ("min_eig", -2e-10), ("null", 2), ("colsum", 2e-12), ("step", 1 + 2e-10)):
        assert not B.structure_ok(dict(s, **{k: v})), k


def test_words():
    check_words()


def test_main_stops_on_tools(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(B, "tools", lambda: {"T1": {"ok": False}, "ok": False})
    monkeypatch.setattr(B, "_job", lambda a: ran.append(a))
    out = tmp_path / "r.json"
    assert B.main([str(out)]) == 1 and not ran
    assert json.load(open(out, encoding="utf-8"))["words"] == {"all": "読まない（道具の行）"}


def test_main_cap_rule(monkeypatch, tmp_path):
    """E: more than 1/4 of the cases at the iteration cap -> (A) not built."""
    monkeypatch.setattr(B, "tools", lambda: {"T1": {"ok": True}, "ok": True})
    monkeypatch.setattr(B, "structure", lambda *a: {"sym": 0, "min_eig": 0, "null": 1, "colsum": 0, "step": 1.0})
    calls = {"n": 0}

    def job(args):
        (k, f, qs) = args
        calls["n"] += 1
        c = _case((4.0, 4.0))
        c["gmres"] = [{"flag": 1 if (f == "M" and k[1] == 0.125) else 0}]
        return (k, f), c
    monkeypatch.setattr(B, "_job", job)
    B.main([str(tmp_path / "r.json"), "--smoke"])
    w = json.load(open(tmp_path / "r.json", encoding="utf-8"))["words"]["solve"]
    assert w["capped_cases"] == 2 and w["word"] == "作れなかった（反復の上限）"


MUTANTS = [
    ("res grids", "for i in range(len(ns) - 3, len(ns)))", "for i in range(len(ns) - 1, len(ns)))"),
    ("res direction", "not (per[i][\"res\"] <= RES_FRAC * v[\"err\"][i])", "not (per[i][\"res\"] >= RES_FRAC * v[\"err\"][i])"),
    ("res NaN passes", "not (per[i][\"res\"] <= RES_FRAC * v[\"err\"][i])", "per[i][\"res\"] > RES_FRAC * v[\"err\"][i]"),
    ("alt tol", "abs(x - y) > ALT_SLOPE_TOL for", "abs(x - y) > 0.5 for"),
    ("alt for C1 too", "if form == \"M\" else None\n", "if True else None\n"),
    ("capped off", "    capped = form == \"M\" and any(", "    capped = False and any("),
    # ("cap for C1" is equivalent: C1's direct solve has no GMRES record, so its gmres entries are None)
    ("rk signed", "    return float(abs(f.sum()) / np.abs(f).sum())", "    return float(f.sum() / np.abs(f).sum())"),
    ("rk not normalised", "    return float(abs(f.sum()) / np.abs(f).sum())", "    return float(abs(f.sum()))"),
    ("far region", "    return dist > FAR", "    return dist > 0"),
    ("subtracted", "    return float(f.sum() / nP)", "    return float(f.sum())"),
    ("T6 rule", "    return bool(all(dd <= T6_FRAC * ee for dd, ee in rows.values()))", "    return True"),
    ("word_iii floor", "    rows = [c[\"rows\"].get(\"Q1|遠|Linf\") for c in cases.values()]\n    why = sorted({unread(x) for x in rows} - {None})",
     "    rows = [c[\"rows\"].get(\"Q1|遠|Linf\") for c in cases.values()]\n    why = []"),
    ("interior line", "\nLINE_INT = 3.8 ", "\nLINE_INT = 3.7 "),
    ("rk line", "\nRK_LINE = 1e-12 ", "\nRK_LINE = 1e-10 "),
    ("floor ignored", "(\"under_floor\", \"床\"), ", ""),
    ("step line", "s[\"step\"] <= T3_LINES[3])", "s[\"step\"] <= 1.01)"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutants_fail(name, old, new, monkeypatch):
    src = open(B.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mut = types.ModuleType("mut_1b")
    mut.__file__ = B.__file__
    exec(compile(src.replace(old, new), "mut_1b", "exec"), mut.__dict__)
    for k in list(vars(B)):
        if not k.startswith("__") and k in mut.__dict__:
            monkeypatch.setattr(B, k, mut.__dict__[k])
    failed = False
    for fn in (check_words, test_constants_and_pred, check_measures, lambda: check_read_case_flags(monkeypatch)):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name
