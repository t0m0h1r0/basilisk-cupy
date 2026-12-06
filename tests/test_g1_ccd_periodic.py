"""#145 pillar 1: prototypes/g1/ccd_periodic.py -- the tool rows (the gate reads the call as CCD; the symbols are D's
closed forms; G1's own symbols are restored), and D's E1-E6 words on synthetic results at their edges, with mutants."""

import copy
import math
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


def m2s_errors(ccd_slope=4.0, cd_slope=4.0, scale=1.0, cd_scale=1.0, prem=0.002):
    r = {}
    for f, sl, sc in (("CCD", ccd_slope, scale), ("CD", cd_slope, cd_scale)):
        e64 = C.M2S_FORMULA[f][64] * sc
        for n in C.M2S_NS:
            r[(f, n, C.T32)] = e64 * (64 / n) ** sl
    r[("CCD", 256, C.T16)] = r[("CCD", 256, C.T32)] * (1 + prem)
    return r


def check_m2s():
    w = C.m2s_words(m2s_errors())
    assert {k: v["word"] for k, v in w.items()} == {f"M2s-{i}": "当たり" for i in range(1, 6)}, w
    W = lambda **kw: {k: v["word"] for k, v in C.m2s_words(m2s_errors(**kw)).items()}    # noqa: E731
    assert W(prem=0.031)["M2s-1"] == "外れ" and W(prem=0.031)["M2s-2"] == "確かめられない（前提）"
    assert W(prem=-0.029)["M2s-1"] == "当たり" and W(prem=-0.031)["M2s-1"] == "外れ"
    assert W(ccd_slope=4.21)["M2s-2"] == "外れ" and W(ccd_slope=3.79)["M2s-2"] == "外れ"
    assert W(scale=1.12)["M2s-3"] == "外れ" and W(scale=0.88)["M2s-3"] == "外れ"
    assert W(scale=1.08)["M2s-3"] == "当たり"
    assert W(cd_slope=4.21)["M2s-4"] == "外れ" and W(cd_scale=1.15)["M2s-4"] == "外れ"
    r = m2s_errors()                                     # CD sizes in [0.9, 1.1] but 128 -> 256 slope 3.74
    r[("CD", 128, C.T32)] *= 0.91
    r[("CD", 256, C.T32)] *= 1.09
    w = C.m2s_words(r)
    assert w["M2s-4"]["word"] == "外れ" and all(0.9 <= q <= 1.1 for q in w["M2s-4"]["over_formula"])
    assert W(scale=1.0, cd_scale=0.8)["M2s-5"] == "外れ"            # ccd / cd = 0.13 / 0.8 = 0.165
    assert W(scale=1.0, cd_scale=1.35)["M2s-5"] == "外れ"           # 0.13 / 1.35 = 0.098
    r = m2s_errors()
    del r[("CD", 128, C.T32)]
    w = C.m2s_words(r)
    assert w["M2s-4"]["word"].startswith("確かめられない") and w["M2s-5"]["word"].startswith("確かめられない")
    assert w["M2s-2"]["word"] == "当たり"
    r = m2s_errors()
    r[("CCD", 256, C.T32)], r[("CCD", 256, C.T16)] = 5e-12, 5e-12
    assert C.m2s_words(r)["M2s-2"]["word"] == "確かめられない（退化）"
    r = m2s_errors()
    r[("CD", 256, C.T32)] = 5e-12
    w = C.m2s_words(r)
    assert w["M2s-4"]["word"] == "確かめられない（退化）" and w["M2s-5"]["word"].startswith("確かめられない")
    r = m2s_errors()                                     # the pairs 64 -> 128, 128 -> 256 (not 32 -> 64)
    r[("CCD", 32, C.T32)] = r[("CCD", 64, C.T32)] * 2 ** 3
    w = C.m2s_words(r)
    assert w["M2s-2"]["word"] == "当たり" and all(abs(x - 4) < 1e-9 for x in w["M2s-2"]["slopes"])
    del r[("CCD", 256, C.T16)]
    assert C.m2s_words(r)["M2s-1"]["word"] == "確かめられない（本が欠けている）"


def check_read_m2s(tmp=None):
    """read_m2s: the recorded errors from the main record, the new runs from the outdir, invalid runs left out."""
    import json
    import os
    import tempfile
    d = tempfile.mkdtemp()
    try:
        r = m2s_errors()
        rec = {"run_commit": "x", "space_M2": {"errors": [r[("CCD", n, C.T32)] for n in C.NS]},
               "compare": {"M2_n64": {"cd": r[("CD", 64, C.T32)]}}, "div_max": {"CCD_M2_n64_T32768": 1e-15}}
        for k in C.runs_m2s():
            json.dump({"error": r[(k[0], k[2], k[3])], "div_max": 1e-15}, open(os.path.join(d, C.name(*k) + ".json"), "w"))
        tool = {"status": "OK", "class": "CCD"}
        res = C.read_m2s(d, rec, tool)
        assert {k: v["word"] for k, v in res["M2s"].items()} == {f"M2s-{i}": "当たり" for i in range(1, 6)}
        assert C.read_m2s(d, rec, {"status": "INVALID", "class": "CD"})["word"].startswith("読まない")
        json.dump({"error": 1.0, "div_max": 1e-9}, open(os.path.join(d, "CD_M2_n128_T32768.json"), "w"))
        res = C.read_m2s(d, rec, tool)
        assert "CD_M2_n128_T32768" in res["invalid"] and res["M2s"]["M2s-4"]["word"].startswith("確かめられない")
        rec["div_max"]["CCD_M2_n64_T32768"] = 1e-9
        assert C.read_m2s(d, rec, tool)["word"] == "読まない（記録の本が無効）"
    finally:
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        os.rmdir(d)


def test_m2s():
    check_m2s()


def test_read_m2s():
    check_read_m2s()


def test_m2s_copy():
    assert C.M2S_NS == (32, 64, 128, 256)
    assert C.M2S_FORMULA == {"CCD": {32: 6.47e-6, 64: 4.09e-7, 128: 2.57e-8, 256: 1.60e-9},
                             "CD": {32: 5.0e-5, 64: 3.1e-6, 128: 1.9e-7, 256: 1.2e-8}}
    assert C.runs_m2s() == [("CCD", "M2", 256, C.T16), ("CD", "M2", 32, C.T32), ("CD", "M2", 128, C.T32),
                            ("CD", "M2", 256, C.T32)]
    for k, v in C.PRED_M2S.items():
        assert set(v) == {"D", "A"}, k


MUTANTS_M2S = [
    ("M2s-1 line", "(\"当たり\" if prem <= 0.03 else \"外れ\")", "(\"当たり\" if prem <= 0.05 else \"外れ\")"),
    ("M2s-1 signed", "    prem = abs(eh - e) / e if", "    prem = (eh - e) / e if"),
    ("M2s-2 width", "\"当たり\" if all(abs(x - 4) <= 0.2 for x in sc) else", "\"当たり\" if all(abs(x - 4) <= 0.3 for x in sc) else"),
    ("M2s-2 premise ignored", "        if w[\"M2s-1\"][\"word\"] != \"当たり\":", "        if False:"),
    ("M2s pairs", "return [math.log2(xs[i] / xs[i + 1]) for i in (1, 2)], xs", "return [math.log2(xs[i] / xs[i + 1]) for i in (0, 1)], xs"),
    ("M2s-3 band", "return q, all(0.9 <= x <= 1.1 for x in q)", "return q, all(0.85 <= x <= 1.15 for x in q)"),
    ("M2s-4 slope ignored", "\"当たり\" if (ok and all(abs(x - 4) <= 0.2 for x in sd)) else", "\"当たり\" if ok else"),
    ("M2s-5 band", "if all(0.10 <= x <= 0.16 for x in rt)", "if all(0.09 <= x <= 0.17 for x in rt)"),
    ("M2s degenerate CCD", "    elif min(ec) < 1e-11:", "    elif False:"),
    ("M2s degenerate CD", "    elif min(ed) < 1e-11:", "    elif False:"),
    ("read: invalid kept", "            invalid[name(*k)] = j[\"div_max\"]\n            continue", "            invalid[name(*k)] = j[\"div_max\"]"),
    ("read: record invalid ignored", "    if rec_invalid:\n        res[\"word\"] = \"読まない（記録の本が無効）\"", "    if False:\n        res[\"word\"] = \"読まない（記録の本が無効）\""),
    ("read: gate ignored", "        res[\"word\"] = \"読まない（門が CCD と判定しない）\"\n        return res\n    r = {", "        pass\n    r = {"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS_M2S)
def test_m2s_mutants_fail(name, old, new, monkeypatch):
    src = open(C.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("g1c_mut3")
    mod.__file__ = C.__file__
    exec(compile(src.replace(old, new), "g1c_mut3", "exec"), mod.__dict__)
    monkeypatch.setattr(C, "m2s_words", mod.m2s_words)
    monkeypatch.setattr(C, "read_m2s", mod.read_m2s)
    failed = False
    for fn in (check_m2s, check_read_m2s):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name


def t6_errors(slope=None, scale=1.0, prem=0.05):
    r = {(n, C.T6_STEPS[n]): scale * C.T6_D_ERR[n] for n in C.T6_NS}
    n0 = C.T6_NS[-1]
    for i, n in enumerate(C.T6_NS):                      # slope given: imposed on the pairs after N = 64
        if slope is not None and n > 64:
            r[(n, C.T6_STEPS[n])] = r[(64, C.T6_STEPS[64])] * (64 / n) ** slope
    r[C.T6_PREMISE] = r[(n0, C.T6_STEPS[n0])] * (1 + prem)
    return r


def check_t6():
    W = lambda **kw: {k: v["word"] for k, v in C.t6_words(t6_errors(**kw)).items()}    # noqa: E731
    assert W() == {"T6-1": "当たり", "T6-2": "当たり", "T6-3": "当たり"}
    assert W(prem=0.11)["T6-1"] == "外れ" and W(prem=0.11)["T6-2"] == "確かめられない（前提）"
    assert W(prem=-0.099)["T6-1"] == "当たり" and W(prem=-0.101)["T6-1"] == "外れ"
    assert W(slope=6.31)["T6-2"] == "外れ" and W(slope=5.69)["T6-2"] == "外れ" and W(slope=6.29)["T6-2"] == "当たり"
    assert W(scale=1.11)["T6-3"] == "外れ" and W(scale=0.89)["T6-3"] == "外れ"
    assert W(scale=1.09)["T6-3"] == "当たり" and W(scale=0.91)["T6-3"] == "当たり"
    r = t6_errors()
    r[(48, C.T6_STEPS[48])] *= 1.15                                    # one grid off D's value
    assert C.t6_words(r)["T6-3"]["word"] == "外れ"
    r = t6_errors()
    r[(32, C.T6_STEPS[32])] = r[(48, C.T6_STEPS[48])] * 100             # the first pair broken: not read
    assert C.t6_words(r)["T6-2"]["word"] == "当たり"
    r = t6_errors()
    r[(96, C.T6_STEPS[96])], r[C.T6_PREMISE] = 5e-12, 5e-12
    assert C.t6_words(r)["T6-2"]["word"] == "確かめられない（退化）"
    r = t6_errors()
    del r[(96, C.T6_STEPS[96])]
    assert C.t6_words(r)["T6-2"]["word"].startswith("確かめられない（本が欠けている")
    assert C.t6_words(r, {(96, C.T6_STEPS[96])})["T6-2"]["word"] == "確かめられない（本が無効）"
    r = t6_errors()
    del r[C.T6_PREMISE]
    assert C.t6_words(r, {C.T6_PREMISE})["T6-1"]["word"] == "確かめられない（本が無効）"
    assert C.t6_words(r)["T6-1"]["word"] == "確かめられない（本が欠けている）"
    assert C.symbols_ok(8.9e-5, 9.2e-5, -1.2152e-3, True)
    for a in ((8.8e-5, 9.0e-5, -1.2152e-3, True), (9.0e-5, 9.3e-5, -1.2152e-3, True), (9.0e-5, 9.1e-5, -1.2142e-3, True),
              (9.0e-5, 9.1e-5, -1.2152e-3, False)):
        assert not C.symbols_ok(*a), a
    t = C.t6_tools()
    assert t["ok_symbols"] and 8.9e-5 <= t["T6_ratio"][0] and t["T6_ratio"][1] <= 9.2e-5
    th = 2 * np.pi * np.fft.fftfreq(64)
    T4, T6 = C.t_symbol(64, "T4"), C.t_symbol(64, "T6")
    assert abs(T4[0] - 1) < 1e-14 and abs(T6[0] - 1) < 1e-14 and np.allclose(T6, T6[(-np.arange(64)) % 64])
    k = 3
    exact = (th[k] / 2) / np.sin(th[k] / 2)
    assert abs(T6[k] - exact) < abs(T4[k] - exact) / 100                  # 6th vs 4th order at theta = 0.29


def test_t6():
    check_t6()


def test_t6_copy():
    assert C.T6_NS == (32, 48, 64, 96) and C.T6_PREMISE == (96, 16384) and C.T6_FORMULA == 8.09e-3   # plan 1 (F, #566)
    assert C.T6_STEPS == {32: 32768, 48: 32768, 64: 32768, 96: 32768} and C.T6_REF == ((128, 32768), (128, 65536))
    assert C.T6_D_ERR == {32: 4.557271e-7, 48: 4.039819e-8, 64: 7.221436e-9, 96: 6.444176e-10}   # D 7455253454 sec. 1
    assert C.T6_D_REF == {(128, 32768): 1.222573e-10, (128, 65536): 1.150173e-10, (96, 16384): 6.733538e-10}
    assert sorted(C.runs_t6()) == sorted([("CCD", "M2", n, 32768) for n in (32, 48, 64, 96, 128)]
                                         + [("CCD", "M2", 96, 16384), ("CCD", "M2", 128, 65536)])
    rr = C.t6_ref_rows({(128, 32768): 1.3e-10})
    assert rr["128_65536"] is None and abs(rr["128_32768"]["minus_D"] - (1.3e-10 - 1.222573e-10)) < 1e-22
    assert abs(rr["128_32768"]["per_step"] - (1.3e-10 - 1.222573e-10) / 32768) < 1e-26
    w = C.t6_words({**t6_errors(), (128, 32768): 1.0, (128, 65536): 1.0})       # N = 128 does not touch the words
    assert {k: v["word"] for k, v in w.items()} == {"T6-1": "当たり", "T6-2": "当たり", "T6-3": "当たり"}
    assert C.T6_BAND == (0.9, 1.1)
    assert all(C.T6_STEPS[n] >= 0.5 / math.sqrt(C.T6_FORMULA * (2 * math.pi / n) ** 6 / 0.415) for n in C.T6_NS)  # D's dt bound (E minor 2)
    assert all(set(v) == {"D", "A"} for v in C.PRED_T6.values())


MUTANTS_T6 = [
    ("T6 coefficient 7/16", "    T = 15.0 / 8.0 - (7.0 / 16.0) * k1 * cot - k2 / 32.0", "    T = 15.0 / 8.0 - (7.0 / 16.0) * k1 * cot + k2 / 32.0"),
    ("T6 kappa1 sign", "    k1 = h * d1.imag", "    k1 = -h * d1.imag"),
    ("T4 in place of T6", "    if tmode == \"T4\":", "    if True:"),
    ("premise line", "(\"当たり\" if pr <= 0.1 else \"外れ\")}", "(\"当たり\" if pr <= 0.2 else \"外れ\")}"),
    ("premise signed", "    pr = abs(eh - e) / e if (e and eh) else None", "    pr = (eh - e) / e if (e and eh) else None"),
    ("slope width", "if all(abs(x - 6) <= 0.3 for x in sl)", "if all(abs(x - 6) <= 0.4 for x in sl)"),
    ("pairs", "for i in (len(T6_NS) - 3, len(T6_NS) - 2)]", "for i in (0, 1)]"),
    ("D band", "if all(T6_BAND[0] <= q <= T6_BAND[1] for q in rt)", "if all(0.8 <= q <= 1.2 for q in rt)"),
    ("D band lower only", "if all(T6_BAND[0] <= q <= T6_BAND[1] for q in rt)", "if all(T6_BAND[0] <= q for q in rt)"),
    ("D values not per N", "    rt = [x / T6_D_ERR[n] for x, n in zip(es, T6_NS)]", "    rt = [x / T6_D_ERR[64] * (64 / n) ** 6 for x, n in zip(es, T6_NS)]"),
    ("reading grid with 128", "T6_NS = (32, 48, 64, 96)\n", "T6_NS = (32, 48, 64, 96, 128)\n"),
    ("premise grid 128", "T6_PREMISE = (96, 16384)\n", "T6_PREMISE = (128, 32768)\n"),
    ("closed-form copy", "T6_D_ERR = {32: 4.557271e-7, 48: 4.039819e-8, 64: 7.221436e-9, 96: 6.444176e-10}",
     "T6_D_ERR = {32: 4.5572e-7, 48: 4.0389e-8, 64: 7.2118e-9, 96: 6.3477e-10}"),
    ("premise ignored", "    if w[\"T6-1\"][\"word\"] != \"当たり\":\n        w[\"T6-2\"]", "    if False:\n        w[\"T6-2\"]"),
    ("degenerate", "    if min(es) < 1e-11:", "    if False:"),
    ("symbol band low", "    return bool(8.9e-5 <= r6min and", "    return bool(8.0e-5 <= r6min and"),
    ("symbol band high", "r6max <= 9.2e-5 and abs(r4", "r6max <= 9.9e-5 and abs(r4"),
    ("symbol T4", "abs(r4 + 1.2152e-3) <= 1e-6 and pos)", "abs(r4 + 1.2152e-3) <= 1e-4 and pos)"),
    ("symbol positivity", "abs(r4 + 1.2152e-3) <= 1e-6 and pos)", "abs(r4 + 1.2152e-3) <= 1e-6)"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS_T6)
def test_t6_mutants_fail(name, old, new, monkeypatch):
    src = open(C.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("g1c_mut4")
    mod.__file__ = C.__file__
    exec(compile(src.replace(old, new), "g1c_mut4", "exec"), mod.__dict__)
    for k in ("t_symbol", "t6_words", "t6_tools", "symbols_ok"):
        monkeypatch.setattr(C, k, getattr(mod, k))
    failed = False
    try:
        check_t6()
    except (Exception, pytest.fail.Exception):          # noqa: BLE001
        failed = True
    assert failed, name


# ---- #566: the T6 runs through the gate (opclass TABLE row prototypes.g1.ccd_periodic:symbols_t6) ----------------
def check_t6_gate(run_P, monkeypatch):
    from prototypes import opclass as OC
    from prototypes.g1 import formal as F
    g = C.tool_row_t6()
    assert g["status"] == "OK" and g["class"] == C.T6_CLASS == "CCD から導いた作用素"
    assert [o["op"] for o in g["record"]["space_ops"]] == ["prototypes.g1.ccd_periodic:symbols_t6"]  # one operator
    a, b = C.symbols_t6(32), C.symbols_ccd(32, "T6")                     # direct inner call = the probed call
    assert sorted(a) == sorted(b) and all(np.array_equal(a[k], b[k]) for k in a)
    assert C.t6_tools()["paths_equal"]
    monkeypatch.setattr(F, "run_P", lambda n, steps, sol: {"T": P.symbols(n)["Tx"]})
    with OC.trace() as tr:
        r6 = run_P(16, 1, "M2", "CCD", "T6")
    ops = [o["op"] for o in OC.space_record(tr)["space_ops"]]
    assert ops == ["prototypes.g1.ccd_periodic:symbols_t6"], ops       # the run's T6 path: call, the table's name
    assert np.array_equal(r6["T"], C.symbols_ccd(16, "T6")["Tx"])
    with OC.trace() as tr:
        run_P(16, 1, "M2", "CCD", "T4")
    assert [o["op"] for o in OC.space_record(tr)["space_ops"]] == ["basilisk_cupy.discretization.ccd:ccd_matrices"]


def test_t6_gate(monkeypatch):
    check_t6_gate(C.run_P, monkeypatch)


def test_t6_gate_counter(monkeypatch):
    """Known counter-case: T4's symbols under the T6 row's name are not read as CCD から導いた作用素."""
    monkeypatch.setattr(C, "symbols_t6", lambda n: C.symbols_ccd(n, "T4", via_call=False))
    C.symbols_t6.__module__, C.symbols_t6.__qualname__ = "prototypes.g1.ccd_periodic", "symbols_t6"
    g = C.tool_row_t6()
    assert g["status"] != "OK" and g["class"] != C.T6_CLASS, g["class"]


MUTANTS_T6_GATE = [
    ("run path not through call", "            P.symbols = lambda m: OC.call(_t6_entry(), m)",
     "            P.symbols = lambda m: _t6_entry()(m)"),
    ("run path T4", "            P.symbols = lambda m: OC.call(_t6_entry(), m)",
     "            P.symbols = lambda m: OC.call(symbols_ccd, m)"),
    ("run path local name", "            P.symbols = lambda m: OC.call(_t6_entry(), m)",
     "            P.symbols = lambda m: OC.call(symbols_t6, m)"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS_T6_GATE)
def test_t6_gate_mutants_fail(name, old, new, monkeypatch):
    src = open(C.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("g1c_mut5")
    mod.__file__ = C.__file__
    exec(compile(src.replace(old, new), "g1c_mut5", "exec"), mod.__dict__)
    failed = False
    try:
        check_t6_gate(mod.run_P, monkeypatch)
    except (Exception, pytest.fail.Exception):          # noqa: BLE001
        failed = True
    assert failed, name


def test_t6_gate_under_main(monkeypatch):
    """#566: the run is `python -m prototypes.g1.ccd_periodic`, so the module runs as __main__ -- the gate must still
    find symbols_t6 in its table (the first launch stopped with __main__:symbols_t6, 表に無い)."""
    from prototypes import opclass as OC
    from prototypes.g1 import formal as F
    mod = types.ModuleType("__main__")
    mod.__file__ = C.__file__
    src = open(C.__file__, encoding="utf-8").read()
    guard = 'if __name__ == "__main__":\n    raise SystemExit(main())\n'
    assert src.count(guard) == 1                          # main must not run here: the guard is cut off
    exec(compile(src.replace(guard, ""), C.__file__, "exec"), mod.__dict__)
    assert mod.symbols_t6.__module__ == "__main__"         # the situation of the real launch
    g = mod.tool_row_t6()
    assert g["status"] == "OK" and g["class"] == "CCD から導いた作用素", g["class"]
    monkeypatch.setattr(F, "run_P", lambda n, steps, sol: {"T": P.symbols(n)["Tx"]})
    with OC.trace() as tr:
        mod.run_P(16, 1, "M2", "CCD", "T6")
    assert [o["op"] for o in OC.space_record(tr)["space_ops"]] == ["prototypes.g1.ccd_periodic:symbols_t6"]
