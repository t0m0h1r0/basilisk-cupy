"""#145 (order 100's road, (2)): prototypes/iface1d/adjoint.py (model (d)) -- the tool rows (T1: the reference T = I is
2nd order; the gate's answer on the one-sided closure call recorded), the structure's known answers (D's minimal set),
the geometry, and the words at their edges with mutants."""

import copy
import types

import numpy as np
import pytest

from prototypes.iface1d import adjoint as A


def test_t1_reference_second_order():
    t = A.t1_row()
    assert t["ok"] and abs(t["slope"] - 2) < 0.1


def test_gate_answer_on_closure_call_is_recorded():
    """The library's CCD with extrapolate closures is not periodic: the gate says 未知（一様でない） -> not OK."""
    g = A.gate_row()
    assert g["status"] != "OK" and all(o["match"] == "一様でない" for o in g["record"]["space_ops"])


def test_structure_known_answers():
    s = A.structure(96, A.PHASES[1], 10.0)
    assert s["D1"] <= 1e-12 and s["D3"] <= 1e-12 and s["D2_re"] <= 1e-12 and s["D2_im"] == 0.0
    assert 0.75 <= s["D4_min"] <= 0.76 and 1.45 <= s["D4_max"] <= 1.46            # D's 0.754 .. 1.457
    assert max(s["D5_BE"], s["D5_TR"], s["D5_BE_pow"], s["D5_TR_pow"]) <= 1 + 1e-9


def test_geometry_fixed_phase():
    for ph in A.PHASES:
        for q in A.QS:
            n = 16 * q
            g1, g2, a1, a2, x1, x2 = A.geometry(n, ph)
            assert abs(a1 - ph[0]) < 1e-9 and abs(a2 - ph[1]) < 1e-9
            assert g2 - g1 - 1 >= 16 and n - (g2 - g1) - 1 >= 16                    # D: phase runs >= 16


def _rec():
    rec = {"T0": {"status": "OK", "class": "CCD"}, "T1": {"ok": True}}
    st = {"D1": 1e-16, "D2_re": 1e-17, "D2_im": 0.0, "D3": 1e-16, "D4_min": 0.75, "D4_max": 1.46, "D5_BE": 1.0,
          "D5_TR": 1.0, "D5_BE_pow": 1.0, "D5_TR_pow": 1.0}
    rec["structure"] = {"k": dict(st)}
    rec["orders"] = {"k": {"order": {"際": [2.0, 2.0], "内部": [2.0, 2.0], "全": [2.0, 2.0]}, "ratio_d_over_b": [2.5, 2.6],
                           "res_ok": True, "degenerate": False}}
    return rec


def check_words():
    w = A.make_words(_rec())
    assert all(w[k] == "当たり" for k in ("D1", "D2", "D3", "D4", "D5", "D6", "D7")), w
    cases = [
        (lambda r: r["structure"]["k"].update(D1=2e-9), "D1", "外れ"),
        (lambda r: r["structure"]["k"].update(D2_im=2e-9), "D2", "外れ"),
        (lambda r: r["structure"]["k"].update(D3=2e-10), "D3", "外れ"),
        (lambda r: r["structure"]["k"].update(D4_min=-0.1), "D4", "外れ"),
        (lambda r: r["structure"]["k"].update(D5_TR_pow=1 + 2e-9), "D5", "外れ"),
        (lambda r: r["orders"]["k"]["order"].update({"際": [2.36, 2.0]}), "D6", "外れ"),
        (lambda r: r["orders"]["k"]["order"].update({"際": [2.34, 1.66]}), "D6", "当たり"),
        (lambda r: r["orders"]["k"].update(res_ok=False), "D6", "確かめられない（残差・退化）"),
        (lambda r: r["orders"]["k"].update(ratio_d_over_b=[1.49, 2.0]), "D7", "外れ"),
        (lambda r: r["orders"]["k"].update(ratio_d_over_b=[4.01, 2.0]), "D7", "外れ"),
    ]
    for ch, key, want in cases:
        r = copy.deepcopy(_rec())
        ch(r)
        assert A.make_words(r)[key] == want, (key, A.make_words(r)[key], want)
    r = _rec()
    r["T0"]["class"] = "未知"
    assert list(A.make_words(r)) == ["all"]
    r = _rec()
    r["T1"]["ok"] = False
    assert list(A.make_words(r)) == ["all"]


def test_words():
    check_words()


def test_prediction_fields():
    for k, v in A.PRED.items():
        assert set(v) == {"D", "A"} and v["D"].startswith("62 " + k), k
    assert A.PHASES == ((0.2, 0.6), (0.4, 0.8), (0.8, 0.4)) and A.QS == (6, 11, 16, 21) and A.RATIOS == (1.0, 10.0, 1e3)


MUTANTS = [
    ("gate ignored", "    if rec[\"T0\"][\"status\"] != \"OK\" or rec[\"T0\"][\"class\"] != \"CCD\":\n        return",
     "    if False:\n        return"),
    ("T1 ignored", "    if not rec[\"T1\"][\"ok\"]:", "    if False:"),
    ("D1 line", "w[\"D1\"] = \"当たり\" if all(v[\"D1\"] <= 1e-9", "w[\"D1\"] = \"当たり\" if all(v[\"D1\"] <= 1e-8"),
    ("D2 imag", " and v[\"D2_im\"] <= 1e-9 for v in S", " for v in S"),
    ("D3 line", "w[\"D3\"] = \"当たり\" if all(v[\"D3\"] <= 1e-10", "w[\"D3\"] = \"当たり\" if all(v[\"D3\"] <= 1e-9"),
    ("D5 powers", "for k in (\"D5_BE\", \"D5_TR\", \"D5_BE_pow\", \"D5_TR_pow\"))", "for k in (\"D5_BE\", \"D5_TR\"))"),
    ("D6 tolerance", "abs(v - 2) <= TOL_ORDER for o in O", "abs(v - 2) <= 0.5 for o in O"),
    ("D6 residual", "    if any(not o[\"res_ok\"] or o[\"degenerate\"] for o in O):", "    if False:"),
    ("D7 band", "1.5 <= x <= 4 for o in O", "1.4 <= x <= 4.1 for o in O"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new, monkeypatch):
    src = open(A.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("adj_mut")
    mod.__file__ = A.__file__
    exec(compile(src.replace(old, new), "adj_mut", "exec"), mod.__dict__)
    monkeypatch.setattr(A, "make_words", mod.make_words)
    failed = False
    try:
        check_words()
    except (Exception, pytest.fail.Exception):              # noqa: BLE001
        failed = True
    assert failed, name
