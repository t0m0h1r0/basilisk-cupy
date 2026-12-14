"""#145 (after #547): prototypes/iface1d/stab.py -- known answers of the tools (the (b) operator is symmetric in the
mass inner product and its steps contract; the constant in the kernel; the steady through L equals the direct solve),
the words of D's 55.5 lines on synthetic records at their edges, and mutants of those lines."""

import copy
import math
import types

import numpy as np
import pytest

from prototypes.iface1d import stab as S


def test_known_answers_small():
    b = S.s_columns("b", 80, 10.0, 10.0, 0.5)
    assert b["S1"] <= 1e-12 and b["S2"] <= 1e-12 and b["S3_re"] <= 1e-12 and b["S3_im"] == 0.0
    assert max(b["S4_BE"], b["S4_TR"], b["S4_BE_powmax"], b["S4_TR_powmax"]) <= 1 + 1e-12 and b["space"] == "基準"
    a = S.s_columns("a", 80, 10.0, 1.0, 0.5)
    assert a["S1"] <= 1e-12 and a["S2"] >= 1e-3 and a["space"] == "CCD"
    v = S.v_columns("b", 10.0, 10.0, 0.5)
    assert v["V1"] <= 1e-6 and v["V2"] <= 1e-9 and v["V5"] <= 100 * S.EPS * v["V5_cond"]


def test_densities_cv_mean():
    from prototypes.iface1d import forms as F
    g = F.Geometry(16, (4 + 0.5) / 16, (11 + 0.5) / 16, 1.0, 1.0)
    m = S.densities("b", g, 10.0)
    assert m[4] == pytest.approx(1.0) and m[5] == pytest.approx(10.0) and m[11] == pytest.approx(10.0)
    assert np.isclose(np.sum(m) / 16, (7 / 16) * 10 + (9 / 16) * 1.0)       # the cv means keep the total mass


def _s(**kw):
    base = {"S1": 1e-15, "S2": 1e-15, "S3_re": -1e-15, "S3_im": 0.0, "S4_BE": 1.0, "S4_TR": 1.0, "S4_BE_powmax": 1.0,
            "S4_TR_powmax": 1.0, "cond": 1e4}
    base.update(kw)
    return base


def base_rec():
    keys = [c[0] for c in S.cases()]
    rec = {"S": {"b": {k: _s() for k in keys}, "a": {k: _s(S2=0.1) for k in keys}, "c": {k: _s(S2=0.02) for k in keys}},
           "S5": {f: {k: 2.0 for k in keys} for f in S.FORMS},
           "S6": {"a": 1.5, "b": 1.0, "c": 1.2},
           "V": {f: {k: {"V1": 1e-10, "V2": 1e-12, "S3_re_here": -1e-15, "V5": 1e-14 if f == "b" else 1e-6, "V5_cond": 1e4}
                     for k in keys} for f in S.FORMS},
           "V3": {f: {k: {"order": {"際": [2.0, 2.0], "内部": [2.0, 2.0], "全": [2.0, 2.0]}, "dt_tool": True}
                      for k in keys} for f in S.FORMS},
           "V4": {f: {k: {"order": [2.0, 2.0, 2.0]} for k in keys} for f in S.FORMS}}
    return rec


def check_words():
    w = S.make_words(base_rec())
    assert all(w["b"][k] == "当たり" for k in ("S1", "S2", "S3", "S4", "S5", "S6", "V1", "V2", "V3", "V4", "V5")), w["b"]
    assert all(w[f][k] == "当たり" for f in "ac" for k in ("S1", "S2", "S5", "V1", "V2", "V4", "V5")), (w["a"], w["c"])
    k0 = S.cases()[1][0]
    cases = [
        (lambda r: r["S"]["b"][k0].update(S1=2e-9), "b", "S1", "外れ"),
        (lambda r: r["S"]["b"][k0].update(S2=2e-9), "b", "S2", "外れ"),
        (lambda r: r["S"]["a"][k0].update(S2=9e-4), "a", "S2", "外れ"),
        (lambda r: r["S"]["b"][k0].update(S3_re=2e-9), "b", "S3", "外れ"),
        (lambda r: r["S"]["b"][k0].update(S3_im=2e-9), "b", "S3", "外れ"),
        (lambda r: r["S"]["b"][k0].update(S4_TR_powmax=1 + 2e-9), "b", "S4", "外れ"),
        (lambda r: r["S"]["b"][k0].update(S4_BE=1 + 2e-9), "b", "S4", "外れ"),
        (lambda r: r["S5"]["c"].update({k0: 2.31}), "c", "S5", "外れ"),
        (lambda r: r["S5"]["c"].update({k0: 2.29}), "c", "S5", "当たり"),
        (lambda r: r["S6"].update(b=1.11), "b", "S6", "外れ"),
        (lambda r: r["V"]["a"][k0].update(V1=2e-6), "a", "V1", "外れ"),
        (lambda r: r["V"]["b"][k0].update(V2=2e-9), "b", "V2", "外れ"),
        (lambda r: [v.update(S3_re_here=1e-3) for v in r["V"]["a"].values()], "a", "V2", "確かめられない（S3 が左半面の組が無い）"),
        (lambda r: r["V3"]["b"][k0]["order"].update({"際": [2.36, 2.0]}), "b", "V3", "外れ"),
        (lambda r: r["V3"]["b"][k0].update(dt_tool=False), "b", "V3", "読めない（Δt の道具の行）"),
        (lambda r: r["V4"]["b"][k0].update(order=[2.0, 2.21, 2.21]), "b", "V4", "外れ"),
        (lambda r: r["V4"]["c"][k0].update(order=[2.0, 2.21, 2.21]), "c", "V4", "外れ"),
        (lambda r: r["V4"]["b"][k0].update(order=[1.5, 4.0, 1.5]), "b", "V4", "読めない（道具の行：次数が m で安定しない）"),
        (lambda r: r["V4"]["a"][k0].update(order=[1.5, 2.0, 2.21]), "a", "V4", "読めない（道具の行：次数が m で安定しない）"),
        (lambda r: r["V"]["a"][k0].update(V1=2e-6, V1_floor=3e-7), "a", "V1", "読めない（床：条件数 × 丸め）"),
        (lambda r: r["V"]["a"][k0].update(V1=2e-6, V1_floor=1e-7), "a", "V1", "外れ"),
        (lambda r: r["V"]["b"][k0].update(V5=100 * S.EPS * 1e4 * 1.01), "b", "V5", "外れ"),
        (lambda r: r["V"]["c"][k0].update(V5=1e3 * S.EPS * 1e4 * 0.99), "c", "V5", "外れ"),
    ]
    for ch, f, key, want in cases:
        r = base_rec()
        ch(r)
        got = S.make_words(r)[f][key]
        assert got == want, (f, key, got, want)


def test_words():
    check_words()


def test_v4_reference_fine_enough():
    """E 7450629193 minor 1: the reference is at least 16 x finer than the finest m read."""
    assert S.REF_M >= 16 * max(S.V4_MS) and S.V4_MS == (16, 32, 64, 128)
    assert S.v4_stable([2.0, 2.1, 2.29]) is True and S.v4_stable([2.0, 2.1, 2.31]) is False


def test_v1_floor_formula():
    """E 7450979898: V1's floor = cond(bordered system) x eps x max|steady| / the error -- written here again."""
    v = S.v_columns("b", 10.0, 1.0, 0.5)
    L, m, g, s, _ = S.operator("b", 144, 10.0, 1.0, 0.5)
    n = 144
    Bm = np.zeros((n + 1, n + 1))
    Bm[:n, :n] = L * m[:, None]
    Bm[:n, n] = 1.0
    Bm[n, 0] = 1.0
    ex = S.R.exact(10.0, 0.5)
    rhs = np.array([(ex["w"](x + g.h / 2) - ex["w"](x - g.h / 2)) / g.h for x in g.x])
    sol = np.linalg.solve(Bm, np.r_[rhs, float(ex["u"](0.0))])[:n]
    want = np.linalg.cond(Bm) * S.EPS * np.abs(sol).max() / float(s["u_err"].max())
    assert v["V1_floor"] == pytest.approx(want, rel=1e-6)


def test_v2_steady_side_uses_mass():
    """E 7450629193 important 2: the long-time limit with a density ratio matches Op p + gamma m = rhs."""
    v = S.v_columns("c", 1.0, 10.0, 0.5)
    assert v["V2"] <= 1e-9


def test_prediction_copied():
    assert S.PRED["S5"] == {"a": (2, 0.3), "b": (2, 0.3), "c": (2, 0.3)} and S.PRED["S6"]["b"] == (1, 0.1)
    assert S.PRED["V3"]["b"] == (2, 0.35) and S.PRED["V4"]["b"] == (2, 0.2) and S.ROUND == 1e-9
    assert S.RATIOS == (1.0, 10.0, 1e3) and S.PHASES == (0.25, 0.5) and S.QS == (5, 9, 13, 17, 21)


MUTANTS = [
    ("S1 line", "x[\"S1\"] = \"当たり\" if all(v[\"S1\"] <= ROUND", "x[\"S1\"] = \"当たり\" if all(v[\"S1\"] <= 1e-8"),
    ("S2 b line", "x[\"S2\"] = \"当たり\" if all(v[\"S2\"] <= ROUND", "x[\"S2\"] = \"当たり\" if all(v[\"S2\"] <= 1e-8"),
    ("S2 ac line", "x[\"S2\"] = \"当たり\" if all(v[\"S2\"] >= 1e-3", "x[\"S2\"] = \"当たり\" if all(v[\"S2\"] >= 1e-4"),
    ("S3 imag", " and v[\"S3_im\"] <= ROUND for v", " for v"),
    ("S4 powers", "for k in (\"S4_BE\", \"S4_TR\", \"S4_BE_powmax\", \"S4_TR_powmax\"))", "for k in (\"S4_BE\", \"S4_TR\"))"),
    ("S5 width", "abs(sl - 2) <= 0.3", "abs(sl - 2) <= 0.5"),
    ("S6 width", "x[\"S6\"] = \"当たり\" if abs(sl - 1) <= 0.1", "x[\"S6\"] = \"当たり\" if abs(sl - 1) <= 0.2"),
    ("V1 line", "            if v[\"V1\"] <= 1e-6:", "            if v[\"V1\"] <= 1e-5:"),
    ("V2 S3 gate", "if f == \"b\" or left[k]]", "if True]"),
    ("V3 dt tool", "            if not all(o[\"dt_tool\"] for o in o3.values()):", "            if False:"),
    ("V3 width", "abs(v - 2) <= 0.35 for o in o3.values()", "abs(v - 2) <= 0.5 for o in o3.values()"),
    ("V4 stability line", "    return len(order) >= 2 and abs(order[-1] - order[-2]) <= 0.2", "    return True"),
    ("V1 floor ignored", "            elif \"V1_floor\" in v and v[\"V1\"] <= 10 * v[\"V1_floor\"]:", "            elif False:"),
    ("V4 width b", "x[\"V4\"] = \"当たり\" if all(abs(v - 2) <= 0.2", "x[\"V4\"] = \"当たり\" if all(abs(v - 2) <= 0.3"),
    ("V5 b line", "v[\"V5\"] <= 100 * EPS * v[\"V5_cond\"]", "v[\"V5\"] <= 1000 * EPS * v[\"V5_cond\"]"),
    ("V5 ac line", "v[\"V5\"] >= 1e3 * EPS * v[\"V5_cond\"]", "v[\"V5\"] >= 1e2 * EPS * v[\"V5_cond\"]"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new, monkeypatch):
    src = open(S.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("stab_mut")
    mod.__file__ = S.__file__
    exec(compile(src.replace(old, new), "stab_mut", "exec"), mod.__dict__)
    monkeypatch.setattr(S, "make_words", mod.make_words)
    monkeypatch.setattr(S, "v4_stable", mod.v4_stable)
    failed = False
    try:
        check_words()
    except (Exception, pytest.fail.Exception):              # noqa: BLE001
        failed = True
    assert failed, name
