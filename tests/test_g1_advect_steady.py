"""#145 F (the steady advecting-field run; D's #518 79.5 / 86.2, head fd41560): prototypes/g1/advect_steady.py -- the
tool rows, D's numbers copied into the predictions, the words at their edges with mutants, and main to its end."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")

from prototypes.g1 import advect_steady as A   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_tools_all_true():
    ok, info = A.tools(verbose=False)
    assert all(ok.values()), (ok, info)


def test_tools_in_launch_form():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH", "")) if p))
    r = subprocess.run([sys.executable, "-m", "prototypes.g1.advect_steady", "--tools"], capture_output=True, text=True,
                       cwd=ROOT, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "G1=True G2=True G3=True" in r.stdout


def test_copy_of_d_numbers():
    d = {k: v["D"] for k, v in A.PRED.items()}
    for tr in ("s", "c"):
        D = A.D_V4[tr]
        for n in A.V4_NS:
            assert "%.6e" % D[n] in d["V-4"], (tr, n)
        assert all("%.3f" % x in d["V-4"] for x in D["slopes"])
        assert "%.6e" % D["premise_e"] in d["V-4"] and "+%.4f" % D["premise"] in d["V-4"]
        assert ("%.1e" % D["roundoff"]).replace("e-0", "e-0") in d["V-4"]
    assert "S-a・4096 ステップ、N = 16・24・32" in d["V-4"] and A.V4_STEPS == 4096 and A.V4_NS == (16, 24, 32)
    assert "2048 と 4096" in d["V-4"] and A.V4_PREMISE == (32, 2048)
    assert "0.9〜1.1" in d["V-4"] and "6 ± 0.3" in d["V-4"] and "≤ 0.10" in d["V-4"] and "≤ 1e-3" in d["V-4"]
    assert A.LINES["V-4"] == {"value": (0.9, 1.1), "slope": (5.7, 6.3), "premise": 0.10, "roundoff": 1e-3}
    for f, v in A.D_A3.items():
        assert "%s %s" % ({"A3": "(A3)", "A1m": "(A1m)"}.get(f, f), "・".join("%.4e" % x for x in v)) in d["A-3"]
    assert "[3.7, 4.3]" in d["A-3"] and "0.9〜1.1" in d["A-3"] and A.LINES["A-3"] == {"ratio": (3.7, 4.3), "value": (0.9, 1.1)}
    for f, x in A.D_A2.items():
        assert ("%g" % x if x >= 0.1 else "%.2e" % x) in d["A-2"]
    assert A.LINES["A-2"] == {"A3": ("<=", 1e-4), "S-b": ("<=", 1e-2), "S-a": ("<=", 1e-2), "A1m": (">=", 0.99)}
    assert "(A3) ≤ 1e-4、S-b・S-a ≤ 1e-2、(A1m) ≥ 0.99" in d["A-2"] and "1e3 h²/ν" in d["A-2"] and A.A2_FAC == 1e3
    assert "≤ 1 + 1e-12" in d["A-1・V-6"] and A.LINES["A-1"] == 1e-12 and A.A1_CFLS == (0.5, 5.0, 50.0)
    assert "%.6e" % A.D_V1["c"] in d["V-1"] and "%.6f" % A.D_V1["Fmax"] in d["V-1"] and "%.6f" % A.D_V1["q2"] in d["V-1"]
    assert "default_rng(1)" in d["V-1"] and A.V1_SEED == 1 and A.V1_N == 12
    assert A.LINES["V-1"] == {"s": ("<=", 1e-12), "c": (">=", 1e-3)}
    for when in ("stage", "start"):
        assert "・".join("%.4e" % x for x in A.D_V7[when]) in d["V-7"]
    assert "Ω = 20" in d["V-7"] and A.V7_OMEGA == 20.0 and "(2.1, 1.3)" in d["V-7"] and A.V7_F1["ph"] == (2.1, 1.3)
    assert "[1.7, 2.3]" in d["V-7"] and A.LINES["V-7"] == {"stage": (3.7, 4.3), "start": (1.7, 2.3), "value": (0.9, 1.1)}
    assert "2.1048e-05・5.2434e-06・1.3089e-06" in d["V-5"]
    assert A.NU == 0.05 and A.T_END == 0.25 and A.A_N == 12 and A.A_STEPS == (8, 16, 32, 64) and A.D_HEAD == "fd41560"


# ---------------------------------------------------------------- V-4 words on synthetic records
def v4_fake(tr="s", over=None):
    D = A.D_V4[tr]
    r = {(n, A.V4_STEPS, tr): {"error": D[n], "div_max": 1e-15, "mom_max": 1e-16} for n in A.V4_NS}
    r[(A.V4_PREMISE[0], A.V4_PREMISE[1], tr)] = {"error": D["premise_e"], "div_max": 1e-15, "mom_max": 1e-16}
    for k, v in (over or {}).items():
        r[k + (tr,)].update(v)
    return r


@pytest.mark.parametrize("tr", ["s", "c"])
def test_v4_hit(tr):
    w = A.v4_word(v4_fake(tr), tr)
    assert w["word"] == "当たり"
    assert w["slopes"] == pytest.approx(A.D_V4[tr]["slopes"], abs=2e-3)
    assert abs(w["premise_signed"] - A.D_V4[tr]["premise"]) < 2e-4


@pytest.mark.parametrize("over,word", [
    ({(32, 2048): {"error": A.D_V4["s"][32] * 1.11}}, "確かめられない（前提：時間の誤差）"),
    ({(32, 2048): {"error": A.D_V4["s"][32] * 0.89}}, "確かめられない（前提：時間の誤差）"),
    ({(32, 2048): {"error": A.D_V4["s"][32] * 0.91}}, "当たり"),
    ({(16, 4096): {"error": A.D_V4["s"][16] * 1.11}}, "外れ"),
    ({(24, 4096): {"error": A.D_V4["s"][24] * 0.89}}, "外れ"),
    ({(16, 4096): {"error": A.D_V4["s"][16] * 1.05}, (24, 4096): {"error": A.D_V4["s"][24] * 1.05}}, "当たり"),
    ({(32, 4096): {"error": 5e-10}, (32, 2048): {"error": 5e-10}}, "読めない（前提：丸めの積もり）"),
    ({(32, 4096): {"error": 9e-12}, (32, 2048): {"error": 9e-12}}, "確かめられない（退化）"),
    ({(24, 4096): {"div_max": 2e-12}}, "確かめられない（本が無効）"),
    ({(24, 4096): {"mom_max": 2e-12}}, "確かめられない（本が無効）"),
])
def test_v4_edges(over, word):
    assert A.v4_word(v4_fake("s", over), "s")["word"] == word


def test_v4_missing():
    r = v4_fake("s")
    r.pop((24, 4096, "s"))
    assert A.v4_word(r, "s")["word"] == "確かめられない（本が欠けている）"


# ---------------------------------------------------------------- A / V-1 / V-7 words
def a_fake():
    a1 = {"%s_s_nu%g_cfl%g" % (f, nu, c): -1e-3 for f in A.FORMS for nu in A.A1_NUS for c in A.A1_CFLS}
    a1.update({"S-a_c_nu%g_cfl%g" % (nu, c): (1.2e-2 if nu == 0 else -1e-3) for nu in A.A1_NUS for c in A.A1_CFLS})
    a2 = dict(A.D_A2)
    a3 = {f: {"diffs": list(v), "ratios": [v[0] / v[1], v[1] / v[2]], "div_max": 1e-14, "mom_max": 1e-14}
          for f, v in A.D_A3.items()}
    return a1, a2, a3


def test_a_words_hit():
    w = A.a_words(*a_fake())
    assert {k: w[k]["word"] for k in ("A-1", "V-6 対照", "A-2", "A-3", "A-5")} == {k: "当たり" for k in
                                                                               ("A-1", "V-6 対照", "A-2", "A-3", "A-5")}


@pytest.mark.parametrize("edit,key", [
    (lambda a1, a2, a3: a1.update({"A3_s_nu0_cfl50": 2e-12}), "A-1"),
    (lambda a1, a2, a3: a1.update({"S-a_c_nu0_cfl0.5": 9e-4}), "V-6 対照"),
    (lambda a1, a2, a3: a1.update({"S-a_c_nu0.05_cfl5": 2e-12}), "V-6 対照"),
    (lambda a1, a2, a3: a2.update({"A3": 2e-4}), "A-2"),
    (lambda a1, a2, a3: a2.update({"S-b": 2e-2}), "A-2"),
    (lambda a1, a2, a3: a2.update({"A1m": 0.98}), "A-2"),
    (lambda a1, a2, a3: a3["A3"].update(ratios=[4.4, 4.0]), "A-3"),
    (lambda a1, a2, a3: a3["S-b"].update(ratios=[4.0, 3.6]), "A-3"),
    (lambda a1, a2, a3: a3["A1m"]["diffs"].__setitem__(1, A.D_A3["A1m"][1] * 1.11), "A-3"),
    (lambda a1, a2, a3: a3["S-a"].update(div_max=2e-12), "A-5"),
    (lambda a1, a2, a3: a3["S-a"].update(mom_max=2e-12), "A-5"),
])
def test_a_words_edges(edit, key):
    a1, a2, a3 = a_fake()
    edit(a1, a2, a3)
    assert A.a_words(a1, a2, a3)[key]["word"] == "外れ"


def test_v1_v7_words():
    assert A.v1_word({"s": 1e-17, "c": 8e-3, "Fmax": 1.0, "q2": 1.0})["word"] == "当たり"
    assert A.v1_word({"s": 2e-12, "c": 8e-3, "Fmax": 1.0, "q2": 1.0})["word"] == "外れ"
    assert A.v1_word({"s": 1e-17, "c": 9e-4, "Fmax": 1.0, "q2": 1.0})["word"] == "外れ"
    r = {w: {"diffs": list(A.D_V7[w]), "ratios": [A.D_V7[w][0] / A.D_V7[w][1], A.D_V7[w][1] / A.D_V7[w][2]]}
         for w in ("stage", "start")}
    assert A.v7_word(r)["word"] == "当たり"
    r["start"]["ratios"] = [2.4, 2.0]
    assert A.v7_word(r)["word"] == "外れ"
    r["start"]["ratios"] = [2.0, 2.0]
    r["stage"]["diffs"][2] *= 1.2
    assert A.v7_word(r)["word"] == "外れ"


@pytest.mark.parametrize("key,val", [("V-4", {"value": (0.9, 0.999), "slope": (5.7, 6.3), "premise": 0.10, "roundoff": 1e-3}),
                                     ("V-4", {"value": (0.9, 1.1), "slope": (5.7, 5.99), "premise": 0.10, "roundoff": 1e-3}),
                                     ("V-4", {"value": (0.9, 1.1), "slope": (5.7, 6.3), "premise": 0.01, "roundoff": 1e-3}),
                                     ("V-4", {"value": (0.9, 1.1), "slope": (5.7, 6.3), "premise": 0.10, "roundoff": 1e-5})])
def test_line_mutants_fail(monkeypatch, key, val):
    monkeypatch.setitem(A.LINES, key, val)
    assert A.v4_word(v4_fake("s"), "s")["word"] != "当たり"


def test_main_to_the_end_small(tmp_path, monkeypatch):
    """The real main to its last write, with the runs made small (E's request on #577)."""
    monkeypatch.setattr(A, "A_N", 8)
    monkeypatch.setattr(A, "A_STEPS", (2, 4, 8, 16))
    monkeypatch.setattr(A, "V4_NS", (8, 10, 12))
    monkeypatch.setattr(A, "V4_STEPS", 16)
    monkeypatch.setattr(A, "V4_PREMISE", (12, 8))
    monkeypatch.setattr(A, "V7_N", 8)
    monkeypatch.setattr(A, "V7_STEPS", (2, 4, 8, 16))
    monkeypatch.setattr(A, "V1_N", 8)
    monkeypatch.setattr(A, "D_V4", {tr: {**A.D_V4[tr], 8: 1.0, 10: 1.0, 12: 1.0} for tr in ("s", "c")})
    out = tmp_path / "o.json"
    assert A.main([str(out)]) == 0
    res = json.load(open(out))
    assert all(res["tools"].values())
    for k in ("A-1", "V-6 対照", "A-2", "A-3", "A-5", "V-5", "V-1", "V-4 主", "V-4 対照", "V-7"):
        assert isinstance(res["words"][k]["word"], str) and res["words"][k]["word"], k
    assert A.main([str(out)]) == 1                        # an existing output is not overwritten


def test_saddle_constraint():
    O, AV, AT, F = A.parts(8)
    rng = np.random.default_rng(3)
    S = A.Saddle(O, AV + AT, 0.01)
    U = S(rng.standard_normal(AV.shape[0]))
    assert np.abs(O["D"] @ U).max() <= 1e-12
