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
    assert failed, name
