"""prototypes/iface1d/adjoint_rhs.py: the right-side correction (D's #518 70), its tool rows and readings; mutants."""

from __future__ import annotations

import json
import os
import tempfile
import types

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
    (R, "gate not scaled", "if c[\"res_max\"] <= A.res_line(k[1], scaled)}", "if c[\"res_max\"] <= A.res_line(k[1], False)}"),
    (A, "gate formula", "    return 1e-10 * max(1.0, r) if scaled else 1e-10", "    return 1e-10 * max(0.1, r) if scaled else 1e-10"),
    (R, "T4 inner mean as every mean", "        vals[\"inner\"].append(np.abs((e - e[inner].mean())[inner]).max())",
     "        vals[\"inner\"].append(np.abs((e - e.mean())[inner]).max())"),
    (R, "T4 (i) bump dropped", "        e = h ** 4 * T4_G(x) + h * h * np.sum(", "        e = h ** 4 * T4_G(x) + 0 * h * h * np.sum("),
    (R, "T4 (ii) range", "(2.9 <= v <= 3.1) if \"|Q1a|\" in k else (3.9 <= v <= 4.1)", "(2.9 <= v <= 4.1)"),
    (A, "Q1c as every mean", "           \"Q1c\": {\"err\": uh - u - (uh - u)[inner].mean(),", "           \"Q1c\": {\"err\": uh - u - (uh - u).mean(),"),
]


@pytest.mark.parametrize("mod,name,old,new", MUTANTS, ids=[m[1] for m in MUTANTS])
def test_mutants_fail(mod, name, old, new, monkeypatch):
    src = open(mod.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mut = types.ModuleType("mut")
    mut.__file__ = mod.__file__
    exec(compile(src.replace(old, new), "mut", "exec"), mut.__dict__)
    names = (("b2", "b3", "jumps", "correction", "c_error", "quantities", "res_line") if mod is A else
             ("c_measured", "c_formula", "t_iv", "t_v", "t4_i", "t4_ii", "t4_ii_ok", "t_vi", "read_v1", "read_slopes", "read_c_slope", "readable", "main"))
    for k in names:
        monkeypatch.setattr(mod, k, getattr(mut, k))
    if mod is R:
        monkeypatch.setattr(mut, "A", A)
    else:
        for k in names:
            monkeypatch.setattr(R.A, k, getattr(mut, k))
    failed = False
    for fn in (check_formula, check_readings, check_stop, check_t4):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name
