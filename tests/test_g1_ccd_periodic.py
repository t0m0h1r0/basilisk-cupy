"""#145 pillar 1: prototypes/g1/ccd_periodic.py -- the tool rows (the gate reads the call as CCD; the symbols are D's
closed forms; G1's own symbols are restored), and D's E1-E6 words on synthetic results at their edges, with mutants."""

import copy
import types

import numpy as np
import pytest

from prototypes.g1 import ccd_periodic as C
from prototypes.g1 import periodic as P


def test_gate_reads_ccd():
    t = C.tool_row()
    assert (t["status"], t["class"]) == ("OK", "CCD")
    assert [o["op"] for o in t["record"]["space_ops"]] == ["basilisk_cupy.discretization.ccd:ccd_matrices"]


def test_symbols_are_ds_closed_forms():
    """#518 60.2: D2_CCD's symbol -kappa''/h^2, kappa'' = 3(1-c)(19+11c)/(23+20c+2c^2); T_CCD = 1 + kappa''/24."""
    for n in (16, 32, 64):
        h = 1.0 / n
        c = np.cos(2 * np.pi * np.fft.fftfreq(n))
        k2 = 3 * (1 - c) * (19 + 11 * c) / (23 + 20 * c + 2 * c * c)
        assert np.abs(C.ccd_d2_symbol(n).real + k2 / h ** 2).max() <= 1e-12 * np.abs(k2 / h ** 2).max()
        S = C.symbols_ccd(n)
        assert np.abs(S["Tx"][:, 0] - (1 + k2 / 24)).max() <= 1e-13
        assert np.abs(S["Ty"][0, :] - (1 + k2 / 24)).max() <= 1e-13
        assert np.abs(S["L"] - (-(k2[:, None] + k2[None, :]) / h ** 2)).max() <= 1e-12 * np.abs(S["L"]).max()
        G = P.symbols(n)
        for k in ("Dx", "Dy", "Gx", "Gy"):                          # the rest of G1's symbols unchanged
            assert np.array_equal(S[k], G[k])


def test_run_restores_g1():
    r = C.run_P(16, 8, "M1", "CCD")
    assert P.symbols is C._G1_SYMBOLS and r["div_max"] <= 1e-12
    r2 = C.run_P(16, 8, "M1", "CD")
    assert P.symbols is C._G1_SYMBOLS and r["error"] != r2["error"]


def base_res():
    return {"div_word": "離散の発散は丸めの程度",
            "time_M1": {"word": "時間 2 次"}, "time_M2": {"word": "時間 2 次"},
            "space_M1": {"word": "確かめられない（時間の誤差）"},
            "space_M2": {"slopes": [4.0, 4.0, 4.0], "word": "空間 4 次以上（周期）"},
            "premise_a": {"ok": True},
            "compare": {"M2_n64": {"ratio": 0.3}, "M1_n16": {"ratio": 0.05}}}


def check_hits():
    assert C.hits(base_res()) == {"E1": "当たり", "E2": "当たり", "E3": "当たり", "E4": "当たり", "E5": "当たり", "E6": "当たり"}
    cases = [
        (lambda r: r.update(div_word="無効の本がある・欠け"), "E1", "外れ"),
        (lambda r: r["time_M2"].update(word="時間 2 次ではない"), "E2", "外れ"),
        (lambda r: r.pop("time_M2"), "E2", "確かめられない"),
        (lambda r: r["space_M1"].update(word="空間 4 次以上（周期）"), "E3", "外れ"),
        (lambda r: r["space_M2"].update(slopes=[4.0, 4.21, 4.0]), "E4", "外れ"),
        (lambda r: r["space_M2"].update(slopes=[4.0, 3.79, 4.0]), "E4", "外れ"),
        (lambda r: r["space_M2"].update(slopes=[4.0, 3.8, 4.0]), "E4", "当たり"),
        (lambda r: r["premise_a"].update(ok=False), "E4", "確かめられない（前提）"),
        (lambda r: r["compare"]["M2_n64"].update(ratio=0.46), "E5", "外れ"),
        (lambda r: r["compare"]["M2_n64"].update(ratio=0.09), "E5", "外れ"),
        (lambda r: r["compare"]["M1_n16"].update(ratio=0.11), "E6", "外れ"),
        (lambda r: r["compare"].pop("M1_n16"), "E6", "確かめられない"),
    ]
    for ch, key, want in cases:
        r = copy.deepcopy(base_res())
        ch(r)
        got = C.hits(r)[key]
        assert got == want, (key, got, want)


def test_hits():
    check_hits()


def test_prediction_fields():
    for k, v in C.PRED.items():
        assert set(v) == {"D", "A"} and v["D"].startswith("60.2 " + k), k
    assert C.T32 == 32768 and C.T16 == 16384 and C.NS == (32, 64, 128, 256) and C.LINE_DIV == 1e-12


MUTANTS = [
    ("E2 any", "h[\"E2\"] = \"当たり\" if all(w == \"時間 2 次\" for w in tw)", "h[\"E2\"] = \"当たり\" if any(w == \"時間 2 次\" for w in tw)"),
    ("E3 word", "h[\"E3\"] = \"当たり\" if w3 == \"確かめられない（時間の誤差）\"", "h[\"E3\"] = \"当たり\" if w3"),
    ("E4 low", "3.8 <= m2[\"slopes\"][1] <= 4.2", "3.7 <= m2[\"slopes\"][1] <= 4.2"),
    ("E4 high", "3.8 <= m2[\"slopes\"][1] <= 4.2", "3.8 <= m2[\"slopes\"][1] <= 4.3"),
    ("E4 premise", "    if not res.get(\"premise_a\") or not res[\"premise_a\"][\"ok\"] or \"slopes\" not in m2:",
     "    if \"slopes\" not in m2:"),
    ("E5 range", "0.1 <= c[\"M2_n64\"][\"ratio\"] <= 0.45", "0.05 <= c[\"M2_n64\"][\"ratio\"] <= 0.45"),
    ("E6 line", "c[\"M1_n16\"][\"ratio\"] <= 0.1 else", "c[\"M1_n16\"][\"ratio\"] <= 0.2 else"),
    ("E1 word", "h[\"E1\"] = \"当たり\" if res.get(\"div_word\") == \"離散の発散は丸めの程度\"", "h[\"E1\"] = \"当たり\" if True"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new, monkeypatch):
    src = open(C.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("g1c_mut")
    mod.__file__ = C.__file__
    exec(compile(src.replace(old, new), "g1c_mut", "exec"), mod.__dict__)
    monkeypatch.setattr(C, "hits", mod.hits)
    failed = False
    try:
        check_hits()
    except (Exception, pytest.fail.Exception):              # noqa: BLE001
        failed = True
    assert failed, name


def check_edges():
    """E 7451219517: the edges of the space word's (b) 0.2 and 4.3 and its 3.8, and the time ratios' [3.3, 4.7]."""
    sw = C.space_word
    assert sw([4.0, 4.0, 4.1999], True, []) == "空間 4 次以上（周期）"              # |s3 - s2| just under 0.2
    assert sw([4.0, 4.0, 4.2001], True, []).startswith("確かめられない（漸近の前）")    # just over
    assert sw([4.0, 4.15, 4.3], True, []) == "空間 4 次以上（周期）"                 # s3 = 4.3: inside
    assert sw([4.0, 4.25, 4.31], True, []).startswith("確かめられない（漸近の前）：打ち消し")
    assert sw([4.0, 3.8, 3.8], True, []) == "空間 4 次以上（周期）"                  # s3 = 3.8: 4 次以上
    assert sw([4.0, 3.8, 3.79], True, []) == "空間 4 次ではない"
    assert sw([4.0, 4.0, 4.0], False, []) == "確かめられない（時間の誤差）"
    assert sw([4.0, 4.0, 4.0], True, ["x"]).startswith("確かめられない（本が無効")
    tw = C.time_word
    assert tw([3.3, 4.7], False) == "時間 2 次" and tw([3.29, 4.0], False) == "時間 2 次ではない"
    assert tw([4.0, 4.71], False) == "時間 2 次ではない" and tw([4.0, 4.0], True) == "確かめられない（本が無効）"


def test_edges():
    check_edges()


EDGE_MUTANTS = [
    ("b width", "    if not (abs(s[2] - s[1]) <= 0.2 and s[2] <= 4.3):", "    if not (abs(s[2] - s[1]) <= 0.3 and s[2] <= 4.3):"),
    ("b upper", "    if not (abs(s[2] - s[1]) <= 0.2 and s[2] <= 4.3):", "    if not (abs(s[2] - s[1]) <= 0.2 and s[2] <= 4.4):"),
    ("3.8 line", "    return \"空間 4 次以上（周期）\" if s[2] >= 3.8 else", "    return \"空間 4 次以上（周期）\" if s[2] >= 3.7 else"),
    ("time low", "all(3.3 <= x <= 4.7 for x in rt)", "all(3.2 <= x <= 4.7 for x in rt)"),
    ("time high", "all(3.3 <= x <= 4.7 for x in rt)", "all(3.3 <= x <= 4.8 for x in rt)"),
    ("premise ignored", "    if not premise_ok:\n        return", "    if False:\n        return"),
]


@pytest.mark.parametrize("name,old,new", EDGE_MUTANTS)
def test_edge_mutants_fail(name, old, new, monkeypatch):
    src = open(C.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("g1c_mut3")
    mod.__file__ = C.__file__
    exec(compile(src.replace(old, new), "g1c_mut3", "exec"), mod.__dict__)
    monkeypatch.setattr(C, "space_word", mod.space_word)
    monkeypatch.setattr(C, "time_word", mod.time_word)
    failed = False
    try:
        check_edges()
    except (Exception, pytest.fail.Exception):              # noqa: BLE001
        failed = True
# ---- M1s (#518 60.3) and the premise-first word -------------------------------------------------------------------
def check_premise_first():
    """D's note: with a failed premise, slopes that look like 4 (or anything) are not read."""
    assert C.space_word([4.0, 4.1, 4.1], False, []) == "確かめられない（時間の誤差）"
    assert C.space_word([4.0, 4.0, 4.0], True, []) == "空間 4 次以上（周期）"
    assert C.space_word([4.0, 3.75, 3.79], True, []) == "空間 4 次ではない"
    assert C.space_word([4.0, 4.0, 4.4], True, []).startswith("確かめられない（漸近の前）：打ち消し")
    assert C.space_word([4.0, 3.7, 4.0], True, []).startswith("確かめられない（漸近の前）")
    assert C.space_word([4.0, 4.0, 4.0], True, ["x"]).startswith("確かめられない（本が無効")


def test_premise_first():
    check_premise_first()


def m1s_errors(ccd_slope=6.0, cd_slope=4.0, scale=1.0, prem=0.07):
    r = {}
    for f, sl, e16 in (("CCD", ccd_slope, 5.77e-7 * scale), ("CD", cd_slope, 6.2e-5)):
        for n in C.M1S_NS:
            r[(f, n, C.M1S_STEPS)] = e16 * (16 / n) ** sl
    r[("CCD", 48, C.M1S_STEPS // 2)] = r[("CCD", 48, C.M1S_STEPS)] * (1 + prem)
    return r


def check_m1s():
    w = C.m1s_words(m1s_errors(scale=1.0))
    assert {k: v["word"] for k, v in w.items()}["M1s-1"] == "当たり" and w["M1s-2"]["word"] == "当たり"
    assert w["M1s-4"]["word"] == "当たり"
    assert C.m1s_words(m1s_errors(prem=0.11))["M1s-2"]["word"] == "確かめられない（前提）"
    assert C.m1s_words(m1s_errors(prem=0.11))["M1s-1"]["word"] == "外れ"
    assert C.m1s_words(m1s_errors(ccd_slope=6.31))["M1s-2"]["word"] == "外れ"
    assert C.m1s_words(m1s_errors(ccd_slope=5.69))["M1s-2"]["word"] == "外れ"
    assert C.m1s_words(m1s_errors(cd_slope=4.31))["M1s-4"]["word"] == "外れ"
    assert C.m1s_words(m1s_errors(scale=1.7))["M1s-3"]["word"] == "外れ"
    assert C.m1s_words(m1s_errors(scale=0.55))["M1s-3"]["word"] == "外れ"
    r = m1s_errors()
    r[("CCD", 48, C.M1S_STEPS)] = 5e-12
    r[("CCD", 48, C.M1S_STEPS // 2)] = 5.1e-12
    assert C.m1s_words(r)["M1s-2"]["word"] == "確かめられない（退化）"
    r = m1s_errors()
    r[("CD", 48, C.M1S_STEPS)] = 5e-12                                   # E 7451377462: CD under 1e-11 -> 退化
    assert C.m1s_words(r)["M1s-4"]["word"] == "確かめられない（退化）"
    r = m1s_errors()
    del r[("CD", 24, C.M1S_STEPS)]
    assert C.m1s_words(r)["M1s-4"]["word"] == "確かめられない（本が欠けている）"


def check_m1s_pairs():
    """E 7451328991: M1s-2 reads the pairs 24 -> 32 and 32 -> 48 (not 16 -> 24): errors with a different slope on the
    first pair give the slopes of the last two pairs."""
    r = {}
    errs = {16: 1.0e-6, 24: 1.0e-6 * (16 / 24) ** 3.0, 32: None, 48: None}             # 16 -> 24: slope 3
    errs[32] = errs[24] * (24 / 32) ** 6.0
    errs[48] = errs[32] * (32 / 48) ** 6.0
    for n, e in errs.items():
        r[("CCD", n, C.M1S_STEPS)] = e
        r[("CD", n, C.M1S_STEPS)] = 6.2e-5 * (16 / n) ** 4
    r[("CCD", 48, C.M1S_STEPS // 2)] = errs[48] * 1.05
    w = C.m1s_words(r)
    assert w["M1s-2"]["word"] == "当たり" and all(abs(x - 6) < 1e-9 for x in w["M1s-2"]["slopes"])


def test_m1s():
    check_m1s()


def test_m1s_pairs():
    check_m1s_pairs()


def test_m1s_copy():
    assert C.M1S_NS == (16, 24, 32, 48) and C.M1S_STEPS == 16384
    assert C.M1S_FORMULA == {16: 5.77e-7, 24: 5.07e-8, 32: 9.02e-9, 48: 7.92e-10}
    for k, v in C.PRED_M1S.items():
        assert set(v) == {"D", "A"}, k


MUTANTS_M1S = [
    ("premise after slopes", "    if not premise_ok:\n        return \"確かめられない（時間の誤差）\"",
     "    if False:\n        return \"確かめられない（時間の誤差）\""),
    ("M1s-1 line", "(\"当たり\" if prem <= 0.10 else \"外れ\")", "(\"当たり\" if prem <= 0.2 else \"外れ\")"),
    ("M1s-2 width", "if all(abs(x - 6) <= 0.3 for x in sc)", "if all(abs(x - 6) <= 0.5 for x in sc)"),
    ("M1s-2 premise ignored", "    elif w[\"M1s-1\"][\"word\"] != \"当たり\":", "    elif False:"),
    ("M1s-3 band", "if all(0.6 <= e / M1S_FORMULA[n] <= 1.6 for e, n in zip(ec, M1S_NS)) else \"外れ\",\n                      \"errors\": ec, \"over",
     "if all(0.5 <= e / M1S_FORMULA[n] <= 1.8 for e, n in zip(ec, M1S_NS)) else \"外れ\",\n                      \"errors\": ec, \"over"),
    ("M1s-4 width", "if all(abs(x - 4) <= 0.3 for x in sd)", "if all(abs(x - 4) <= 0.5 for x in sd)"),
    ("pairs (E)", "for i in (1, 2)], e", "for i in (0, 1)], e"),
    ("degenerate CD (E)", "    elif any(x < 1e-11 for x in ed):", "    elif False:"),
    ("degenerate CCD", "    elif any(x < 1e-11 for x in ec):", "    elif False:"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS_M1S)
def test_m1s_mutants_fail(name, old, new, monkeypatch):
    src = open(C.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("g1c_mut2")
    mod.__file__ = C.__file__
    exec(compile(src.replace(old, new), "g1c_mut2", "exec"), mod.__dict__)
    monkeypatch.setattr(C, "m1s_words", mod.m1s_words)
    monkeypatch.setattr(C, "space_word", mod.space_word)
    failed = False
    for fn in (check_m1s, check_premise_first, check_m1s_pairs):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name
