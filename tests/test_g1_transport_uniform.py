"""PR-2 (#145 B 7459396278; D's #518 76.3-76.6, head 193f9bc): prototypes/g1/transport_uniform.py -- the tool rows,
D's numbers copied into the predictions, and the words on synthetic records at their edges, with mutants."""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from prototypes.g1 import transport_uniform as T


def test_tools_all_true():
    ok, info = T.tools(verbose=False)
    assert all(ok.values()), (ok, info)


def test_tools_in_launch_form():
    """The tool rows under ``python -m`` (the launch form: the gate's names must not be __main__'s)."""
    r = subprocess.run([sys.executable, "-m", "prototypes.g1.transport_uniform", "--tools"], capture_output=True,
                       text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "G1=True G2=True" in r.stdout


def test_copy_of_d_numbers():
    """A's constants are the numbers in D's text (PRED[..]["D"])."""
    d = {k: v["D"] for k, v in T.PRED.items()}
    for n in T.T1_NS:
        assert ("%.4e" % T.D_T1[n]).replace("e-04", "e-4").lstrip("-") in d["T-1"]
    assert "−1/9450" in d["T-1"] and abs(T.D_T1_FORMULA + 1.058e-4) < 1e-7
    for n in T.T5_NS:
        assert "%.4e" % T.D_T6[n] in d["T-6"]
    for x in T.D_T5:
        assert "%.3f" % x in d["T-5"]
    for x in T.D_T7:
        assert "%.3f" % x in d["T-7"]
    assert "%.6e" % T.D_T4["32_32768"] in d["T-4"] and "%.6e" % T.D_T4["32_65536"] in d["T-4"]
    assert "+%.4f" % T.D_T4["premise"] in d["T-4"]
    assert "+2.3e-14" in d["T-8"] and T.D_T8 == 2.3e-14
    assert "≤ 0.10" in d["T-4"] and T.LINES["T-4"] == 0.10
    assert "6 ± 0.3" in d["T-5"] and T.LINES["T-5"] == (5.7, 6.3)
    assert "0.8〜1.25" in d["T-6"] and T.LINES["T-6"] == (0.8, 1.25)
    assert "[3.3, 4.7]" in d["T-7"] and T.LINES["T-7"] == (3.3, 4.7)
    assert "6 ± 0.2" in d["T-1"] and T.LINES["T-1"] == {"slope": (5.8, 6.2), "ratio": (0.9, 1.1)}
    assert "≤ 1e-12" in d["T-2"] and "≤ 1e-12" in d["T-3"] and T.LINES["T-2"] == T.LINES["T-3"] == 1e-12
    assert "1 + 1e-12" in d["T-8"] and T.LINES["T-8"] == 1e-12
    assert "1.3e-16" in d["T-6"] and "1e-3" in d["T-6"] and T.ROUND_PER_STEP == 1.3e-16 and T.LINES["roundoff"] == 1e-3
    assert "1e-11" in d["退化"] and T.DEGEN == 1e-11
    assert T.U0 == (1.0, 0.5) and T.NU == 0.05 and T.T_END == 0.5
    t9 = d["T-9 本"]
    for n in T.T9_NS:
        assert "%.6e" % T.D_T9[n] in t9
    assert "%.6e" % T.D_T9["premise_e"] in t9 and "+%.4f" % T.D_T9["premise"] in t9
    assert all("%.3f" % x in t9 for x in T.D_T9["slopes"]) and "9.4e-04" in t9 and T.D_T9["roundoff"] == 9.4e-04
    assert "N = 32・48・64、ステップ数 65536" in t9 and T.T9_NS == (32, 48, 64) and T.T9_STEPS == 65536
    assert "32768 と 65536" in t9 and T.T9_PREMISE == (64, 32768)
    assert "≤ 0.10" in t9 and "6 ± 0.3" in t9 and "0.8〜1.25" in t9 and "≤ 1e-3" in t9
    assert T.LINES["T-9"] == {"premise": 0.10, "slope": (5.7, 6.3), "ratio": (0.8, 1.25)}


def test_runs_cover_the_readings():
    ks = set(T.runs())
    assert {("M1", "T6", 32, 32768), ("M1", "T6", 32, 65536)} <= ks
    assert {("M1", "T6", n, 65536) for n in (16, 24, 32)} <= ks
    assert {("M1", "T6", 64, s) for s in (64, 128, 256, 512)} <= ks
    assert {("M2", "T6", n, 65536) for n in (32, 48, 64)} | {("M2", "T6", 64, 32768)} <= ks
    assert len(ks) == len(T.runs()) == 12


# ---------------------------------------------------------------- synthetic records
def fake(outdir, over=None, drop=(), t7=(4.0, 4.0)):
    """Records with D's values (T-4 / T-6), fields whose successive differences have ratios t7."""
    over = over or {}
    base = {("M1", "T6", 32, 32768): T.D_T4["32_32768"], ("M1", "T6", 32, 65536): T.D_T6[32],
            ("M1", "T6", 16, 65536): T.D_T6[16], ("M1", "T6", 24, 65536): T.D_T6[24]}
    d = [1e-6, 1e-6 / t7[0], 1e-6 / t7[0] / t7[1]]
    acc = [0.0, d[0], d[0] + d[1], d[0] + d[1] + d[2]]
    for i, s in enumerate(T.T7_STEPS):
        base[("M1", "T6", 64, s)] = 1e-6
    for n in T.T9_NS:
        base[("M2", "T6", n, 65536)] = T.D_T9[n]
    base[("M2", "T6", 64, 32768)] = T.D_T9["premise_e"]
    for k, e in base.items():
        if k in drop:
            continue
        j = {"error": e, "error_u": e * 0.99, "error_v": e, "div_max": 1e-15, "mom_max": 1e-18}
        j.update(over.get(k, {}))
        p = os.path.join(outdir, T.name(k))
        json.dump(j, open(p + ".json", "w"))
        if k[2] == 64 and k[0] == "M1":
            i = T.T7_STEPS.index(k[3])
            np.savez(p + ".npz", u=np.full((2, 2), acc[i]), v=np.zeros((2, 2)))


def W(tmp_path, **kw):
    fake(str(tmp_path), **kw)
    return T.words(str(tmp_path))


def test_words_hit(tmp_path):
    w = W(tmp_path)
    ks = ("T-3", "T-4", "T-5", "T-6", "T-7", "T-9")
    assert {k: w[k]["word"] for k in ks} == {k: "当たり" for k in ks}
    assert abs(w["T-9"]["premise_signed"] - 0.0713) < 1e-3 and abs(w["T-9"]["roundoff"] - 9.4e-4) < 1e-5
    assert w["T-9"]["slopes"] == pytest.approx(T.D_T9["slopes"], abs=1e-3)
    assert abs(w["T-4"]["signed"] - 0.0128) < 1e-3
    assert w["T-6"]["over_D"] == pytest.approx([1.0, 1.0, 1.0])


@pytest.mark.parametrize("kw,key,word", [
    (dict(over={("M1", "T6", 32, 32768): {"error": T.D_T6[32] * 1.11}}), "T-4", "外れ"),
    (dict(over={("M1", "T6", 32, 32768): {"error": T.D_T6[32] * 1.11}}), "T-5", "確かめられない（前提）"),
    (dict(over={("M1", "T6", 32, 32768): {"error": T.D_T6[32] * 0.89}}), "T-4", "外れ"),
    (dict(over={("M1", "T6", 16, 65536): {"error": T.D_T6[16] * 1.26}}), "T-6", "外れ"),
    (dict(over={("M1", "T6", 16, 65536): {"error": T.D_T6[16] * 0.79}}), "T-6", "外れ"),
    (dict(over={("M1", "T6", 16, 65536): {"error": T.D_T6[16] * 1.8}}), "T-5", "外れ"),
    (dict(over={("M1", "T6", 24, 65536): {"div_max": 2e-12}}), "T-3", "外れ"),
    (dict(over={("M1", "T6", 24, 65536): {"mom_max": 2e-12}}), "T-3", "外れ"),
    (dict(over={("M1", "T6", 24, 65536): {"div_max": 2e-12}}), "T-5", "確かめられない（本が欠けているか無効）"),
    (dict(drop=[("M1", "T6", 64, 128)]), "T-7", "確かめられない（本が欠けているか無効）"),
    (dict(drop=[("M1", "T6", 64, 128)]), "T-3", "確かめられない（本が欠けている）"),
    (dict(t7=(4.8, 4.0)), "T-7", "外れ"),
    (dict(over={("M2", "T6", 64, 32768): {"error": T.D_T9[64] * 1.11}}), "T-9", "確かめられない（前提：時間の誤差）"),
    (dict(over={("M2", "T6", 64, 32768): {"error": T.D_T9[64] * 1.09}}), "T-9", "当たり"),
    (dict(over={("M2", "T6", 64, 32768): {"error": T.D_T9[64] * 0.8}}), "T-9", "確かめられない（前提：時間の誤差）"),
    (dict(over={("M2", "T6", 64, 32768): {"error": T.D_T9[64] * 0.91}}), "T-9", "当たり"),
    (dict(over={("M2", "T6", 64, 65536): {"error": 8.4e-9}, ("M2", "T6", 64, 32768): {"error": 8.4e-9}}), "T-9",
     "読めない（前提：丸めの積もり）"),
    (dict(over={("M2", "T6", 32, 65536): {"error": T.D_T9[32] * 1.26}}), "T-9", "外れ"),
    (dict(over={("M2", "T6", 48, 65536): {"error": T.D_T9[48] * 0.79}}), "T-9", "外れ"),
    (dict(over={("M2", "T6", 32, 65536): {"error": T.D_T9[32] * 1.2}}), "T-9", "外れ"),
    (dict(drop=[("M2", "T6", 48, 65536)]), "T-9", "確かめられない（本が欠けているか無効）"),
    (dict(over={("M2", "T6", 48, 65536): {"div_max": 2e-12}}), "T-9", "確かめられない（本が欠けているか無効）"),
    (dict(t7=(4.0, 3.2)), "T-7", "外れ"),
    (dict(over={("M1", "T6", 32, 65536): {"error": 9e-12}, ("M1", "T6", 32, 32768): {"error": 9e-12}}), "T-6",
     "確かめられない（退化）"),
    (dict(over={("M1", "T6", 32, 65536): {"error": 8e-9}, ("M1", "T6", 32, 32768): {"error": 8e-9}}), "T-6",
     "確かめられない（丸めの前提）"),
])
def test_words_edges(tmp_path, kw, key, word):
    assert W(tmp_path, **kw)[key]["word"] == word


def test_operator_words():
    assert T.t1_word(T.t1_rows())["word"] == "当たり"
    assert T.t2_word({8: {"commutator": 2e-12, "symmetric": 0.0}})["word"] == "外れ"
    assert T.t2_word({8: {"commutator": 0.0, "symmetric": 2e-12}})["word"] == "外れ"
    assert T.t8_word({"a": 2e-12})["word"] == "外れ" and T.t8_word({"a": 9e-13})["word"] == "当たり"
    bad = {n: {"rel": -1.2e-4 * (2 * math.pi / n) ** 6, "over_theta6": -1.2e-4} for n in T.T1_NS}
    assert T.t1_word(bad)["word"] == "外れ"                           # 1.134 x the formula


@pytest.mark.parametrize("line,val", [("T-4", 0.012), ("T-5", (5.995, 6.3)), ("T-6", (0.8, 0.999)),
                                      ("T-7", (4.01, 4.7)), ("roundoff", 1e-4)])
def test_line_mutants_fail(tmp_path, monkeypatch, line, val):
    """A line moved changes a word on the hit record (each line is read)."""
    monkeypatch.setitem(T.LINES, line, val)
    w = W(tmp_path)
    assert any(w[k]["word"] != "当たり" for k in ("T-4", "T-5", "T-6", "T-7"))


def test_transport_symbol_is_ccd_d1():
    for n in (8, 16, 32):
        d1 = np.fft.fft(T.ccd_d1(n, via_call=False)[:, 0])
        assert np.abs(T.transport_symbol(n) - d1).max() <= 1e-12 * np.abs(d1).max()
        assert np.abs(T.transport_symbol(n).real).max() <= 1e-12 * np.abs(d1).max()     # purely imaginary


def test_outdir_not_empty_refused(tmp_path):
    (tmp_path / "x").write_text("x")
    assert T.main([str(tmp_path), str(tmp_path / "o.json")]) == 1


@pytest.mark.parametrize("val", [{"premise": 0.07, "slope": (5.7, 6.3), "ratio": (0.8, 1.25)},
                                 {"premise": 0.10, "slope": (5.7, 6.0), "ratio": (0.8, 1.25)},
                                 {"premise": 0.10, "slope": (5.7, 6.3), "ratio": (0.8, 0.999)}])
def test_t9_line_mutants_fail(tmp_path, monkeypatch, val):
    monkeypatch.setitem(T.LINES, "T-9", val)
    assert W(tmp_path)["T-9"]["word"] != "当たり"


def test_main_to_the_end_small(tmp_path, monkeypatch):
    """The real main to its last write (E 7461410037: the record's JSON failed on tuple keys), with the runs made
    short: the run keys carry their step counts, so the workers run what the parent lists."""
    monkeypatch.setattr(T, "T4_RUNS", ((16, 32), (16, 64)))
    monkeypatch.setattr(T, "T5_NS", (8, 12, 16))
    monkeypatch.setattr(T, "T5_STEPS", 64)
    monkeypatch.setattr(T, "T7_N", 8)
    monkeypatch.setattr(T, "T7_STEPS", (4, 8, 16, 32))
    monkeypatch.setattr(T, "T9_NS", (8, 12, 16))
    monkeypatch.setattr(T, "T9_STEPS", 64)
    monkeypatch.setattr(T, "T9_PREMISE", (16, 32))
    monkeypatch.setattr(T, "D_T6", {8: 1.0, 12: 1.0, 16: 1.0})          # the D numbers of the real grids are not read here
    monkeypatch.setattr(T, "D_T9", {**T.D_T9, 8: 1.0, 12: 1.0, 16: 1.0})
    monkeypatch.setenv("WORKERS", "2")
    out = tmp_path / "o.json"
    assert T.main([str(tmp_path / "runs"), str(out)]) == 0
    res = json.load(open(out))
    assert all(res["tools"].values())
    for k in ("T-1", "T-2", "T-3", "T-4", "T-5", "T-6", "T-7", "T-8", "T-9"):
        assert isinstance(res["words"][k]["word"], str) and res["words"][k]["word"]
    assert res["words"]["missing"] == [] and len(res["words"]["errors"]) == len(T.runs())
    assert res["words"]["T-4"]["D"]["32_32768"] == 1.134843e-08
