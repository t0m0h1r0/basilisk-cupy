"""#145 F 7450042672: prototypes/iface1d (the 1-D still-interface solve stage, three forms) -- known answers of the
tools first (the gate's classes, the plain controls' orders, the exact reproduction, the bordered solve, the
eliminated operator), then the words of D's lines on synthetic records at their edges, and mutants of those lines."""

import copy
import math
import types

import numpy as np
import pytest

from prototypes import opclass as OC
from prototypes.iface1d import forms as F
from prototypes.iface1d import run as R


# ---- the tools' known answers ----------------------------------------------------------------------------------------
def test_gate_classes_and_phase():
    t = R.tool_rows({})
    assert {f: (t["T1_" + f]["status"], t["T1_" + f]["class"]) for f in "abc"} == {
        "a": ("OK", "CCD"), "b": ("OK", "基準"), "c": ("OK", "CD")}
    assert t["T2"] is True


def test_plain_controls_and_forms_small():
    """Two small grids (n = 80, 144; a = 1/2): the plain CCD is 6th order, the plain Pade 4th, (b) 2nd; residual small."""
    def order(form, r, plain):
        e = []
        for n in (80, 144):
            s = R.solve(form, n, r, 0.5, plain)
            assert s["res"] <= 1e-10
            e.append(s["u_err"].max() / s["scale"])
        return math.log(e[0] / e[1]) / math.log(144 / 80)
    assert abs(order("a", 1.0, True) - 6) < 0.35
    assert abs(order("c", 1.0, True) - 4) < 0.35
    assert abs(order("b", 10.0, False) - 2) < 0.35


def test_exact_reproduction_tool():
    """The piecewise polynomial meets the conditions (residual ~ 0); (a) reproduces p = 3, (c) p = 2, (b) constants."""
    for f, p in (("a", 3), ("c", 2), ("b", 0)):
        err, cres, _ = R.r1_solve(f, p)
        assert err <= 1e-9 and cres <= 1e-12, (f, p, err, cres)


def test_eliminated_operator_b_conserves():
    s = R.solve("b", 80, 10.0, 0.5)
    Op = F.eliminated("b", s["g"], s["A"])
    assert np.abs(Op.sum(axis=0)).max() <= 1e-9 * np.abs(Op).max()
    s = R.solve("a", 80, 10.0, 0.5)
    Op = F.eliminated("a", s["g"], s["A"])
    u = R.exact(10.0, 0.5)
    assert Op.shape == (80, 80)


def test_interface_off_node_and_widths():
    with pytest.raises(ValueError):
        F.Geometry(16, 0.25, 0.75, 1.0, 1.0)                      # on a node
    with pytest.raises(ValueError):
        F.Geometry(16, (4 + 0.5) / 16, (6 + 0.5) / 16, 1.0, 1.0)   # a phase of fewer than 4 nodes


def test_d2_references_in_the_gate():
    t = 2 * np.pi * np.fft.fftfreq(64)

    def op(sym):
        def apply(f):
            return None, np.fft.ifft(sym * np.fft.fft(f)) * 64 ** 2
        return apply
    assert OC.classify(op(-12 * (1 - np.cos(t)) / (5 + np.cos(t)))) == ("CD", "CD:pade2-4")
    assert OC.classify(op(-2 * (1 - np.cos(t))))[0] == "基準"
    assert OC.classify(op(-(t ** 2)))[0] == "未知"                    # the exact second derivative is no class


# ---- the words on synthetic records ----------------------------------------------------------------------------------
def _orders(o):
    return {"order": {"際": [o, o], "内部": [o, o], "全": [o, o]}, "T3": True, "T5": True, "degenerate": False,
            "du_order": {"際": [4.0, 4.0], "内部": [4.0, 4.0]}}


def base_record():
    rec = {"tools": {"T1_a": {"status": "OK"}, "T1_b": {"status": "OK"}, "T1_c": {"status": "OK"}, "T2": True},
           "R1": {"a": {p: (1e-13, 0, 1) for p in range(5)} | {5: (1e-5, 0, 1)},
                  "b": {0: (1e-14, 0, 1), 1: (1e-14, 0, 1), 2: (1e-4, 0, 1)},
                  "c": {p: (1e-13, 0, 1) for p in range(4)} | {4: (1e-5, 0, 1)}},
           "R2": {"a": 1e-12, "c": 1e-12},
           "orders": {"a": {"10_0.5": _orders(4.0)}, "b": {"10_0.5": _orders(2.0)}, "c": {"10_0.5": _orders(3.0)}}}
    good_b = {"colsum_max": 1e-14, "drift": 1e-14, "eig_real_max": -1.0, "eig_imag_max": 0.0, "eig_scale": 1e4,
              "power_norm_max": 1.0, "cond": 1.0}
    rec["R7_10"] = {"b": {"%g" % r: dict(good_b, cond=1e3 * max(r, 1.0)) for r in R.RATIOS},
                    "a": {"%g" % r: {"colsum_near_max": 1e-2, "drift": 1e-8} for r in R.RATIOS},
                    "c": {"%g" % r: {"colsum_near_max": 1e-2, "drift": 1e-8} for r in R.RATIOS}}
    return rec


def check_words():
    w = R.make_words(base_record())
    for f in "ac":
        assert all(w[f][k] == "当たり" for k in ("R1", "R2", "R3_R5_R6", "R7", "R8")), (f, w[f])
    assert w["a"]["R4"] == "当たり"
    assert all(w["b"][k] == "当たり" for k in ("R1_p2", "R3_R5_R6", "R7", "R8", "R9", "R10")), w["b"]
    assert w["b"]["R1"].startswith("確かめられない")
    # the edges of the lines
    cases = [
        (lambda r: r["orders"]["a"]["10_0.5"].update(_orders(4.36)), "a", "R3_R5_R6", "外れ"),
        (lambda r: r["orders"]["a"]["10_0.5"].update(_orders(4.34)), "a", "R3_R5_R6", "当たり"),
        (lambda r: r["orders"]["c"]["10_0.5"]["order"].update({"内部": [4.0, 4.0]}), "c", "R3_R5_R6", "外れ"),
        (lambda r: r["orders"]["b"]["10_0.5"].update(T5=False), "b", "R3_R5_R6", "確かめられない"),
        (lambda r: r["orders"]["a"]["10_0.5"].update(degenerate=True), "a", "R3_R5_R6", "確かめられない"),
        (lambda r: r["R1"]["a"].update({4: (2e-9, 0, 1)}), "a", "R1", "外れ"),
        (lambda r: r["R1"]["a"].update({5: (9e-7, 0, 1)}), "a", "R1", "外れ"),
        (lambda r: r["R1"]["c"].update({3: (2e-9, 0, 1)}), "c", "R1", "外れ"),
        (lambda r: r["R1"]["b"].update({2: (9e-7, 0, 1)}), "b", "R1_p2", "外れ"),
        (lambda r: r["R2"].update(a=2e-9), "a", "R2", "外れ"),
        (lambda r: r["orders"]["a"]["10_0.5"]["du_order"].update({"内部": [4.4, 4.4]}), "a", "R4", "外れ"),
        (lambda r: r["R7_10"]["a"]["10"].update(colsum_near_max=9e-4), "a", "R7", "外れ"),
        (lambda r: r["R7_10"]["c"]["1"].update(colsum_near_max=0.0), "c", "R7", "当たり"),       # ratio 1 not read
        (lambda r: r["R7_10"]["c"]["10"].update(drift=9e-11), "c", "R8", "外れ"),
        (lambda r: r["R7_10"]["b"]["10"].update(colsum_max=2e-12), "b", "R7", "外れ"),
        (lambda r: r["R7_10"]["b"]["10"].update(drift=2e-12), "b", "R8", "外れ"),
        (lambda r: r["R7_10"]["b"]["10"].update(eig_real_max=1e-5), "b", "R9", "外れ"),
        (lambda r: r["R7_10"]["b"]["10"].update(eig_imag_max=1e-5), "b", "R9", "外れ"),
        (lambda r: r["R7_10"]["b"]["10"].update(power_norm_max=1.001), "b", "R9", "外れ"),
        (lambda r: r["R7_10"]["b"]["1000"].update(cond=1e3 * 1e3 ** 1.3), "b", "R10", "外れ"),
    ]
    for change, f, key, want in cases:
        rec = base_record()
        change(rec)
        got = R.make_words(rec)[f][key]
        assert got == want, (f, key, got, want)
    rec = base_record()
    rec["tools"]["T1_c"]["status"] = "INVALID"
    w = R.make_words(rec)
    assert w["c"] == {"all": "読まない（道具の行 T1・T2）"} and w["a"]["R3_R5_R6"] == "当たり"
    rec = base_record()
    rec["tools"]["T2"] = False
    assert all("all" in v for v in R.make_words(rec).values())


def test_words():
    check_words()


def check_tool_lines():
    """E 7450327353 minor 1: T5 (10 x the floor), the degenerate line (1e-11), T4's word."""
    errs = {"際": [1e-3, 1e-9], "内部": [1e-3, 1e-9], "全": [1e-3, 1e-9]}
    assert R.t5_ok(errs, 0.99e-10) is True and R.t5_ok(errs, 1.01e-10) is False
    assert R.t3_ok([1e-12, 1e-10]) is True and R.t3_ok([1e-12, 1.01e-10]) is False      # E: T3's line 1e-10
    assert R.is_degenerate(errs) is False
    assert R.is_degenerate({"全": [1e-3, 0.9e-11]}) is True and R.is_degenerate({"全": [1e-3, 1.1e-11]}) is False
    ok = {"a": {"order": {"全": [6.0, 6.2]}}, "c": {"order": {"全": [4.0, 3.9]}}}
    assert R.t4_word(ok) == {"a": True, "c": True}
    bad = {"a": {"order": {"全": [6.0, 6.36]}}, "c": {"order": {"全": [4.0, None]}}}
    assert R.t4_word(bad) == {"a": False, "c": False}


def test_tool_lines():
    check_tool_lines()


def test_prediction_source_fields():
    """F (#422): D's text and A's reading are separate fields; R1's D text carries D's own line >= 1e-6."""
    for k, v in R.PRED_SOURCE.items():
        assert set(v) == {"D", "A"} and v["D"] and v["A"], k
    assert "「ならない」は ≥ 1e-6" in R.PRED_SOURCE["R1"]["D"]


def test_prediction_copied():
    """D 7450139148 (#518 55.3): the copy written here again."""
    assert R.PRED["R1"] == {"a": 4, "b": 1, "c": 3}
    assert R.PRED["R3"] == {"a": (4, 4, 4), "b": (2, 2, 2), "c": (3, 3, 3)}
    assert R.PRED["R4"] == {"a": (4, 4)}
    assert R.TOL_ORDER == 0.35 and R.NEED == {"a": "CCD", "b": "基準", "c": "CD"}
    assert R.QS == (1, 5, 9, 13, 17, 21) and R.PHASES == (0.25, 0.5, 0.75)
    assert R.RATIOS == (1.0, 10.0, 1e3, 0.1, 1e-3) and R.K == 6


MUTANTS = [
    ("order tolerance", "if v is None or abs(v - w) > TOL_ORDER:", "if v is None or abs(v - w) > 0.5:"),
    ("unread ignored", "        if not (o[\"T3\"] and o[\"T5\"]) or o[\"degenerate\"]:\n            unread.append(key)\n            continue",
     "        if False:\n            unread.append(key)\n            continue"),
    ("R1 rounding line", "w[\"R1\"] = \"当たり\" if all(r1[q][0] <= 1e-9", "w[\"R1\"] = \"当たり\" if all(r1[q][0] <= 1e-8"),
    ("R1 not-rounding line", "and r1[p + 1][0] >= 1e-6 else", "and r1[p + 1][0] >= 1e-7 else"),
    ("R2 line", "w[\"R2\"] = \"当たり\" if record[\"R2\"][f] <= 1e-9", "w[\"R2\"] = \"当たり\" if record[\"R2\"][f] <= 1e-8"),
    ("R4 tolerance", "ok = all(abs(v - 4) <= TOL_ORDER", "ok = all(abs(v - 4) <= 0.5"),
    ("R7 b", "w[\"R7\"] = \"当たり\" if all(v[\"colsum_max\"] <= 1e-12", "w[\"R7\"] = \"当たり\" if all(v[\"colsum_max\"] <= 1e-11"),
    ("R8 b", "w[\"R8\"] = \"当たり\" if all(v[\"drift\"] <= 1e-12", "w[\"R8\"] = \"当たり\" if all(v[\"drift\"] <= 1e-11"),
    ("R9 imag", " and v[\"eig_imag_max\"] <= 1e-10 * v[\"eig_scale\"]", ""),
    ("R9 power", "and v[\"power_norm_max\"] <= 1 + 1e-10", "and v[\"power_norm_max\"] <= 1.01"),
    ("R10 width", "w[\"R10\"] = \"当たり\" if abs(slope - 1) <= 0.2", "w[\"R10\"] = \"当たり\" if abs(slope - 1) <= 0.5"),
    ("R7 ac line", "w[\"R7\"] = \"当たり\" if all(v[\"colsum_near_max\"] >= 1e-3", "w[\"R7\"] = \"当たり\" if all(v[\"colsum_near_max\"] >= 1e-4"),
    ("R7 ac ratio 1 read", "for k, v in R7.items() if k != \"1\") else \"外れ\"\n            w[\"R8\"]",
     "for k, v in R7.items()) else \"外れ\"\n            w[\"R8\"]"),
    ("R8 ac line", "w[\"R8\"] = \"当たり\" if all(v[\"drift\"] >= 1e-10", "w[\"R8\"] = \"当たり\" if all(v[\"drift\"] >= 1e-11"),
    ("tools ignored", "    tools_ok = {f: record[\"tools\"][\"T1_\" + f][\"status\"] == \"OK\" and record[\"tools\"][\"T2\"] for f in FORMS}",
     "    tools_ok = {f: True for f in FORMS}"),
    ("phase ignored", "== \"OK\" and record[\"tools\"][\"T2\"] for f in FORMS}", "== \"OK\" for f in FORMS}"),
    ("T3 line (E)", "    return max(res) <= 1e-10", "    return max(res) <= 1e-6"),
    ("T5 line (E)", "    return all(errs[k][-1] >= 10 * fl for k in errs)", "    return all(errs[k][-1] >= 0 * fl for k in errs)"),
    ("degenerate line (E)", "    return any(v[-1] < 1e-11 for v in errs.values())", "    return False"),
    ("T4 word always (E)", "    return {f: all(v is not None and abs(v - w) <= TOL_ORDER for v in T4[f][\"order\"][\"全\"]) for f, w in",
     "    return {f: True or all(v is not None and abs(v - w) <= TOL_ORDER for v in T4[f][\"order\"][\"全\"]) for f, w in"),
    ("b R1 read as a", "        if f == \"b\":                               # D: (b)'s p <= 1", "        if False:                               # D: (b)'s p <= 1"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new, monkeypatch):
    src = open(R.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("iface_run_mut")
    mod.__file__ = R.__file__
    exec(compile(src.replace(old, new), "iface_run_mut", "exec"), mod.__dict__)
    monkeypatch.setattr(R, "make_words", mod.make_words)
    monkeypatch.setattr(R, "hit_orders", mod.hit_orders)
    failed = False
    monkeypatch.setattr(R, "t5_ok", mod.t5_ok)
    monkeypatch.setattr(R, "t3_ok", mod.t3_ok)
    monkeypatch.setattr(R, "is_degenerate", mod.is_degenerate)
    monkeypatch.setattr(R, "t4_word", mod.t4_word)
    for fn in (check_words, check_tool_lines):
        try:
            fn()
        except (Exception, pytest.fail.Exception):              # noqa: BLE001
            failed = True
    assert failed, name
