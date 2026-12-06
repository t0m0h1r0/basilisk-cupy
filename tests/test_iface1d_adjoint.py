"""#145: prototypes/iface1d/adjoint.py (model (d)) with E's reading spec v1-1.2.1 -- the tool rows (T1: the reference
T = I is 2nd order; T0: the gate reads the one-sided closure calls as "CCD（片側の閉じ方つき）"; the phase gate), the
structure's known answers (D's minimal set), and the spec's words at their edges with mutants."""

import copy
import types

import numpy as np
import pytest

from prototypes.iface1d import adjoint as A


def test_t1_reference_second_order():
    t = A.t1_row()
    assert t["ok"] and abs(t["slope"] - 2) < 0.1


def test_gate_reads_closed_ccd():
    g = A.gate_row()
    assert (g["status"], g["class"]) == ("OK", "CCD")
    assert all(o["match"] == "CCD（片側の閉じ方つき）" for o in g["record"]["space_ops"])


def test_structure_known_answers():
    s = A.structure(96, A.PHASES[1], 10.0)
    assert s["D1"] <= 1e-12 and s["D3"] <= 1e-12 and s["D2_re"] <= 1e-12 and s["D2_im"] == 0.0
    assert 0.75 <= s["D4_min"] <= 0.76 and 1.45 <= s["D4_max"] <= 1.46            # D's 0.754 .. 1.457
    assert max(s["D5_BE"], s["D5_TR"], s["D5_BE_pow"], s["D5_TR_pow"]) <= 1 + 1e-9


def test_spec_grid_and_phases():
    """E v1.1: q - 1 a multiple of 8, the phase a on every grid for both interfaces, the phase runs >= 16 nodes."""
    assert A.SPEC_QS == (9, 17, 25, 33, 41, 49) and A.SPEC_PHASES == (1 / 8, 1 / 4, 3 / 8, 1 / 2)
    assert A.SPEC_RATIOS == (1.0, 10.0, 1e3, 0.1, 1e-3) and A.DELTA == 1 / 16
    for q in A.SPEC_QS:
        assert (q - 1) % 8 == 0
        for a in A.SPEC_PHASES:
            g1, g2, a1, a2, x1, x2 = A.geometry(16 * q, (a, a))
            assert abs(a1 - a) < 1e-9 and abs(a2 - a) < 1e-9 and g2 - g1 - 1 >= 16


def test_one_grid_rows_present():
    e = A.errors_one_grid(144, 1 / 8, 10.0)
    for reg in ("際セル", "近傍", "内部", "全"):
        assert e[("Q1", reg)][0] is not None
    for kind in ("flux", "post"):
        for sd in ("+", "-"):
            for reg in ("際セル", "近傍"):
                assert e[("du_%s" % kind, sd, reg)][0] is not None and e[("sigma_%s" % kind, sd, reg)][0] is not None
    assert e["res"] <= 1e-10


def _case(o_near=2.0, o_int=4.0, o_r=2.0, o_r3=2.0, under=False):
    rows = {}
    for reg in ("際セル", "近傍", "全"):
        for nm in ("Linf", "L2"):
            rows["Q1|%s|%s" % (reg, nm)] = {"order": [o_near, o_near], "under_floor": under}
    for nm in ("Linf", "L2"):
        rows["Q1|内部|%s" % nm] = {"order": [o_int, o_int], "under_floor": False}
    for name in ("du", "sigma"):
        for kind in ("flux", "post"):
            for sd in ("+", "-"):
                for reg in ("際セル", "近傍"):
                    for nm in ("Linf", "L2"):
                        rows["%s_%s|%s|%s|%s" % (name, kind, sd, reg, nm)] = {"order": [o_r, o_r], "under_floor": False}
    for k in ("jump_u", "jump_sigma", "sigma_err_plus", "sigma_err_minus"):
        rows["R3|%s|Linf" % k] = {"order": [o_r3, o_r3], "under_floor": False}
    return {"rows": rows, "res_max": 1e-12}


def _rec(**kw):
    return {(a, r): _case(**kw) for a in A.SPEC_PHASES for r in A.SPEC_RATIOS}


TOOLS = {"T0": {"status": "OK", "class": "CCD"}, "T1": {"ok": True}, "phase": True}


def check_words():
    w = A.make_words_spec(_rec(), TOOLS)
    assert w["M2"] == "界面の近く 2 次以上" and w["M1"] == "内部 3.8 以上"
    assert all(w["%s_%s" % (t, k)] == "研究の目標：届いた" for t in ("R1", "R2") for k in ("flux", "post"))
    assert w["R3_離散"]["jump_u"] == "2 次以上"
    rec = _rec()
    rec[(1 / 8, 10.0)]["rows"]["Q1|近傍|L2"]["order"] = [1.79, 2.0]
    assert A.make_words_spec(rec, TOOLS)["M2"] == "界面の近く 2 次以上ではない"
    rec = _rec()
    rec[(1 / 2, 10.0)]["rows"]["Q1|全|Linf"]["order"] = [1.7, 1.7]                   # the 1/2 row alone fails
    assert A.make_words_spec(rec, TOOLS)["M2"] == "1/2 の位相で届かない（成立としない）"
    rec = _rec()
    rec[(3 / 8, 1e3)]["rows"]["Q1|際セル|Linf"]["under_floor"] = True
    assert A.make_words_spec(rec, TOOLS)["M2"] == "読めない（床・欠け）"
    rec = _rec()
    rec[(1 / 4, 0.1)]["rows"]["Q1|内部|L2"]["order"] = [3.79, 4.0]
    assert A.make_words_spec(rec, TOOLS)["M1"] == "内部 3.8 に届かない"
    rec = _rec()
    rec[(1 / 4, 0.1)]["rows"]["du_post|-|近傍|Linf"]["order"] = [1.0, 1.0]
    w = A.make_words_spec(rec, TOOLS)
    assert w["R1_post"] == "研究の目標：届かない" and w["R1_flux"] == "研究の目標：届いた"
    rec = _rec()
    rec[(1 / 2, 1e3)]["rows"]["sigma_flux|+|際セル|L2"]["order"] = [1.79, 1.9]       # R: all four phases
    assert A.make_words_spec(rec, TOOLS)["R2_flux"] == "研究の目標：届かない"
    rec = _rec()
    rec[(1 / 8, 1.0)]["rows"]["R3|jump_sigma|Linf"]["order"] = [1.0, 1.2]
    assert A.make_words_spec(rec, TOOLS)["R3_離散"]["jump_sigma"] == "1 次"
    rec[(1 / 8, 1.0)]["rows"]["R3|jump_sigma|Linf"]["order"] = [0.5, 1.2]
    assert A.make_words_spec(rec, TOOLS)["R3_離散"]["jump_sigma"] == "0.50"
    for bad in ({"T0": {"status": "INVALID", "class": "未知"}}, {"T1": {"ok": False}}, {"phase": False}):
        t = dict(TOOLS, **bad)
        assert A.make_words_spec(_rec(), t) == {"all": "読まない（道具の行）"}
    rec = _rec()
    rec[(1 / 8, 1.0)]["res_max"] = 2e-10
    assert A.make_words_spec(rec, TOOLS)["残差"] == "読めない（残差）"
    rec[(1 / 8, 1.0)]["rows"]["Q1|全|Linf"]["order"] = [1.0, 1.0]                 # off the residual gate: not read
    w = A.make_words_spec(rec, TOOLS)
    assert w["M2"] == "界面の近く 2 次以上" and w["残差"] == "読めない（残差）"
    assert A.make_words_spec(rec, TOOLS, res_scaled=True)["M2"] == "界面の近く 2 次以上"          # r = 1: 2e-10 > 1e-10: off the gate
    rec[(1 / 8, 10.0)]["res_max"] = 5e-10                                                      # on the scaled gate (1e-9)
    rec[(1 / 8, 10.0)]["rows"]["Q1|全|Linf"]["order"] = [1.0, 1.0]
    assert A.make_words_spec(rec, TOOLS, res_scaled=True)["M2"] == "界面の近く 2 次以上ではない"
    assert A.make_words_spec(rec, TOOLS)["M2"] == "界面の近く 2 次以上"
    rec = _rec()
    for c in rec.values():
        c["rows"].update({"Q1c" + k[2:]: dict(v) for k, v in list(c["rows"].items()) if k.startswith("Q1|")})
        c["rows"]["Q1c|内部|L2"]["order"] = [3.0, 3.0]
    assert A.make_words_spec(rec, TOOLS)["M1"] == "内部 3.8 以上"
    assert A.make_words_spec(rec, TOOLS, q1="Q1c")["M1"] == "内部 3.8 に届かない"
    rec = _rec()
    rec[(3 / 8, 1e-3)]["rows"]["Q1|内部|Linf"]["order"] = [3.79, 4.0]              # M1 reads L-inf as well as L2
    assert A.make_words_spec(rec, TOOLS)["M1"] == "内部 3.8 に届かない"
    rec = _rec()
    rec[(1 / 4, 10.0)]["rows"]["R3|sigma_err_minus|Linf"]["order"] = [1.0, 1.2]    # R3 true value: both sides
    w = A.make_words_spec(rec, TOOLS)
    assert w["R3_真値"]["sigma_err_minus"] == "1 次" and w["R3_真値"]["sigma_err_plus"] == "2 次以上"
    rec = _rec()
    rec[(1 / 4, 10.0)]["rows"]["R3|sigma_err_plus|Linf"]["order"] = [0.5, 1.2]
    w = A.make_words_spec(rec, TOOLS)
    assert w["R3_真値"]["sigma_err_plus"] == "0.50" and w["R3_真値"]["sigma_err_minus"] == "2 次以上"
    assert A.under_floor(9.9e-14, 1e-14) and not A.under_floor(1.01e-13, 1e-14)  # the floor factor is 10


def check_m34():
    good = {"D1": 1e-16, "D2_re": 1e-17, "D3": 1e-16, "D5_BE": 1.0, "D5_TR": 1.0, "D5_BE_pow": 1.0, "D5_TR_pow": 1.0}
    assert A.m34([good])["条件5"] == "前提を満たす"
    for k, v, col in (("D1", 2e-9, "M4"), ("D3", 2e-10, "M3"), ("D2_re", 2e-10, "M4"), ("D5_TR_pow", 1 + 2e-10, "M4")):
        w = A.m34([dict(good, **{k: v})])
        assert w["条件5"] == "採らない（条件 5）" and w[col].endswith("でない"), k


def check_v13():
    m, dom = np.zeros(8, bool), np.ones(8, bool)
    m[:2] = True
    assert abs(A._norms(np.ones(8), 2 * np.r_[np.ones(2), 3 * np.ones(6)], m, dom)[2] - 1 / (2 * np.sqrt(7))) < 1e-14
    assert abs(A._norms(np.ones(8), 2 * np.ones(8), m)[2] - 0.5) < 1e-14
    rec = _rec()
    for c in rec.values():
        c["rows"].update({k[:-2] + "L2v13": dict(v) for k, v in list(c["rows"].items()) if k.endswith("|L2")})
        c["rows"]["Q1|近傍|L2v13"] = {"order": [1.0, 1.0], "under_floor": False}
    assert A.make_words_spec(rec, TOOLS)["M2"] == "界面の近く 2 次以上"
    assert A.make_words_spec(rec, TOOLS, "L2v13")["M2"] == "界面の近く 2 次以上ではない"
    W4 = A.m4_word_v13
    assert W4({"path": "eig", "pow": 1.0}) == "安定" and W4({"path": "eig", "pow": 1 + 2e-10}) == "1 を超える"
    assert W4({"path": "pow", "pow_BE": 1 + 5e-11, "pow_TR": 1.0, "fl_pow": 0.0}) == "安定"
    assert W4({"path": "pow", "pow_BE": 1 + 1e-9, "pow_TR": 1.0, "fl_pow": 2e-10}) == "読めない（丸めの床）"
    assert W4({"path": "pow", "pow_BE": 1.0, "pow_TR": 1 + 1e-9, "fl_pow": 1e-11}) == "1 を超える"
    n = 16
    lam = -np.linspace(0.0, 1e8, n)
    for x, want in ((5.0, "安定"), (1e3, "1 を超える")):           # the eigenvalue floor is 10 eps ||L||
        la = lam.copy()
        la[0] = x * A.EPS * 1e8
        row = A.m4_v13(A._sym_op(n, la), 1.0)
        assert row["path"] == "eig" and W4(row) == want, x
    lam1 = -np.linspace(0.0, 1.0, n)
    la = lam1.copy()
    la[0] = 5e-12                                   # above the floor (10 eps), |r| - 1 = 5e-12, |r|^200 - 1 = 1e-9
    assert W4(A.m4_v13(A._sym_op(n, la), 1.0)) == "1 を超える"
    la[0] = 3.0                                     # tau l = 3: backward Euler |r| = 0.5, the trapezoid |r| = 5
    row = A.m4_v13(A._sym_op(n, la), 1.0)
    assert row["r_BE"] < 1 < row["r_TR"] and W4(row) == "1 を超える"
    Lj = np.zeros((4, 4))
    Lj[2, 3] = 1.0
    Lj[:2, :2] = -np.eye(2)
    assert A.m4_v13(Lj, 1.0)["path"] == "pow" and A.m4_v13(-np.eye(4), 1.0)["path"] == "eig"
    t = A.t13_iii()
    assert t["ok"] and t["words"]["a"] == "1 を超える" and t["words"]["b"] == "1 を超える", t
    good = {"D1": 1e-16, "D2_re": 1e-17, "D3": 1e-16, "D5_BE": 1.0, "D5_TR": 1.0, "D5_BE_pow": 1.0, "D5_TR_pow": 1.0}
    st = [dict(good, v13={"D1": 1e-16, "path": "eig", "pow": 1.0}),
          dict(good, D5_TR_pow=1 + 8e-10, v13={"D1": 1e-16, "path": "eig", "pow": 1.0})]
    assert A.m34_v13(st) == {"M3": "保存", "M4": "対称・安定", "条件5": "前提を満たす"}
    assert A.m34(st)["M4"] == "対称・安定でない"                                   # v1.2.1 unchanged
    st[1]["v13"] = {"D1": 2e-9, "path": "pow", "pow_BE": 1 + 1e-9, "pow_TR": 1.0, "fl_pow": 2e-10}
    assert A.m34_v13(st)["M4"] == "読めない（丸めの床）" and A.m34_v13(st)["条件5"] == "読めない"
    st[1]["v13"]["fl_pow"] = 1e-12
    assert A.m34_v13(st)["M4"] == "対称・安定でない（1 を超える）" and A.m34_v13(st)["条件5"] == "採らない（条件 5）"
    st[1]["v13"]["pow_BE"] = 1.0
    assert A.m34_v13(st)["M4"] == "対称でない" and A.m34_v13(st)["条件5"] == "採らない（条件 5）"
    st[1]["v13"] = {"D1": 1e-16, "path": "eig", "pow": 1.0}
    st[1]["D3"] = 2e-10
    assert A.m34_v13(st)["条件5"] == "採らない（条件 5）"


def test_v13():
    check_v13()


def test_words():
    check_words()


def test_m34():
    check_m34()


def test_summary_line():
    s = A.summary({"M1": "x", "R3_離散": {"jump_u": "2 次以上"}}, 20)
    assert s.startswith("SUMMARY cases=20 words=2 ") and "R3_離散:jump_u=2 次以上" in s


def test_prediction_fields():
    for k, v in A.PRED.items():
        assert set(v) == {"D", "A"} and v["D"].startswith("62 " + k), k
    assert A.LINE_NEAR == 1.8 and A.LINE_INT == 3.8 and A.THEORY_ORDER == 2


MUTANTS = [
    ("tools ignored", "    if tools[\"T0\"][\"status\"] != \"OK\" or tools[\"T0\"][\"class\"] != \"CCD\" or not tools[\"T1\"][\"ok\"] or not tools[\"phase\"]:",
     "    if False:"),
    ("phase gate ignored", " or not tools[\"phase\"]:", ":"),
    ("near line", "LINE_NEAR, LINE_INT = 1.8, 3.8", "LINE_NEAR, LINE_INT = 1.7, 3.8"),
    ("interior line", "LINE_NEAR, LINE_INT = 1.8, 3.8", "LINE_NEAR, LINE_INT = 1.8, 3.7"),
    ("floor ignored", "    if any(x[2][\"under_floor\"] for x in sel):\n        return \"unread\"", "    if False:\n        return \"unread\""),
    ("half row ignored", "if all(x == \"ok\" for x in m2_half) else", "if True else"),
    ("R phases only 3", "            ws = [word_line(_row(rec, \"%s_%s|%s|%s|%s\" % (name, kind, sd, reg, nm)), LINE_NEAR)",
     "            ws = [word_line(_row(rec, \"%s_%s|%s|%s|%s\" % (name, kind, sd, reg, nm)), LINE_NEAR, SPEC_PHASES[:3])"),
    ("band 1.8", "return \"2 次以上\" if w >= 1.8 else", "return \"2 次以上\" if w >= 1.0 else"),
    ("band 0.8", "(\"1 次\" if w >= 0.8 else", "(\"1 次\" if w >= 0.4 else"),
    ("residual ignored", "    if any(c[\"res_max\"] > res_line(k[1], res_scaled) for k, c in rec.items()):", "    if False:"),
    ("M3 line", "cons = all(v[\"D3\"] <= 1e-10 for v in S)", "cons = all(v[\"D3\"] <= 1e-9 for v in S)"),
    ("floor factor 10 -> 0", "    return err < 10 * fl", "    return err < 0 * fl"),
    ("floor factor 10 -> 1", "    return err < 10 * fl", "    return err < 1 * fl"),
    ("M1 interior from L2 only", "    m1 = [word_line(_row(rec, \"%s|内部|%s\" % (q1, nm)), LINE_INT) for nm in (\"Linf\", l2)]",
     "    m1 = [word_line(_row(rec, \"%s|内部|%s\" % (q1, nm)), LINE_INT) for nm in (l2,)]"),
    ("R3 true-value bands use plus only", "for k in (\"sigma_err_plus\", \"sigma_err_minus\")}",
     "for k in (\"sigma_err_plus\", \"sigma_err_plus\")}"),
    ("residual cases kept", "    rec = {k: c for k, c in rec.items() if c[\"res_max\"] <= res_line(k[1], res_scaled)}", "    pass"),
    ("residual gate not scaled", "if c[\"res_max\"] <= res_line(k[1], res_scaled)}", "if c[\"res_max\"] <= 1e-10}"),
    ("v13 L2 over the region", "max(np.sqrt(np.mean(ref[dom] ** 2)), 1e-300)", "max(np.sqrt(np.mean(ref[m] ** 2)), 1e-300)"),
    ("v13 L2 as a sum", "float(np.sqrt(np.mean(err[m] ** 2)) /", "float(np.sqrt(np.sum(err[m] ** 2)) /"),
    ("v13 eigen floor 10 -> 0", "        fl = 10 * EPS * nL", "        fl = 0 * EPS * nL"),
    ("v13 eigen floor 10 -> 1e6", "        fl = 10 * EPS * nL", "        fl = 1e6 * EPS * nL"),
    ("v13 pow floor x10 -> x1", "    return \"1 を超える\" if exc > 10 * row[\"fl_pow\"] else", "    return \"1 を超える\" if exc > 1 * row[\"fl_pow\"] else"),
    ("v13 pow line", "    if exc <= LINE_STAB:", "    if exc <= 1e-8:"),
    ("v13 eig line", "        return \"安定\" if row[\"pow\"] <= 1 + LINE_STAB else", "        return \"安定\" if row[\"pow\"] <= 1 + 1e-8 else"),
    ("v13 powers not taken", "\"pow\": max(rm, rm ** POW_K)})", "\"pow\": rm})"),
    ("v13 TR ignored", "        rm = float(max(r_be.max(), r_tr.max()))", "        rm = float(r_be.max())"),
    ("v13 Jordan ignored", "    if d1 <= 1e-9 and force != \"pow\":", "    if force != \"pow\":"),
    ("v13 asym called sym", "        m4 = \"対称・安定\" if sym else \"対称でない\"", "        m4 = \"対称・安定\""),
    ("v13 unread before over", "    if \"1 を超える\" in ws:", "    if False:"),
    ("v13 c5 ignores M3", "(\"前提を満たす\" if (cons and m4 == \"対称・安定\") else", "(\"前提を満たす\" if (m4 == \"対称・安定\") else"),
    ("M4 stability", "stab = all(v[\"D2_re\"] <= 1e-10 and v[k] <= 1 + 1e-10", "stab = all(v[k] <= 1 + 1e-10"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new, monkeypatch):
    src = open(A.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("adj_mut")
    mod.__file__ = A.__file__
    exec(compile(src.replace(old, new), "adj_mut", "exec"), mod.__dict__)
    for k in ("make_words_spec", "word_line", "band", "m34", "_row", "under_floor", "res_line", "_norms", "m4_v13", "m4_word_v13",
              "m34_v13", "t13_iii", "_sym_op", "_pow_max"):
        monkeypatch.setattr(A, k, getattr(mod, k))
    failed = False
    for fn in (check_words, check_m34, check_v13):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name
