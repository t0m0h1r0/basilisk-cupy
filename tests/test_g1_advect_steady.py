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
    r = {(n, A.V4_STEPS, tr): {"error": D[n], "div_max": 1e-15, "mom_max": 1e-16, "steps": A.V4_STEPS} for n in A.V4_NS}
    r[(A.V4_PREMISE[0], A.V4_PREMISE[1], tr)] = {"error": D["premise_e"], "div_max": 1e-15, "mom_max": 1e-16,
                                                 "steps": A.V4_PREMISE[1]}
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
    ({(24, 4096): {"div_max": 6e-12}}, "確かめられない（本が無効）"),
    ({(24, 4096): {"mom_max": 6e-12}}, "確かめられない（本が無効）"),
    ({(32, 2048): {"mom_max": 3e-12}}, "確かめられない（本が無効）"),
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


# ---------------------------------------------------------------- E #580 7462633380: what K1 cannot see, and the stops
def test_march_measures_div_and_momentum():
    r = A.march(8, 4, "S-a")
    assert 0.0 < r["div_max"] <= 1e-12 and 0.0 < r["mom_max"] <= 1e-12       # measured (not a constant 0), at roundoff


def test_k4_copy():
    assert A.E_K4 == {"S-a": 7.801063e-06, "S-b": 8.068748e-06, "A1m": 8.875112e-06, "A3": 2.028913e-05}
    assert (A.K4_N, A.K4_STEPS) == (12, 64)
    assert A.TOOL_LINES == {"K1": 1e-12, "K2": 1e-10, "K3_T6": (8.9e-5, 9.2e-5), "K3_iota_slope": 0.3, "K4": 1e-6,
                            "S1": 1e-3}                            # E 7462693252: the lines' sizes are pinned


def _k4_only(monkeypatch):
    """K4 through the real tool rows (E 7462693252: not a copy of its code in the test)."""
    return A.tools(verbose=False)[0]["K4"]


@pytest.mark.parametrize("name", ["transport sign", "forcing coefficient", "A1m forcing time", "S-b stage time"])
# each case changes one form's run (or all): K4 must look at every form (the real tools(), not a copy)
def test_k4_sees_the_mutants(monkeypatch, name):
    A._OPS.clear()
    if name == "transport sign":
        real = A.adv
        monkeypatch.setattr(A, "adv", lambda O, F, form: -real(O, F, form))
    elif name == "forcing coefficient":
        real_f = A.forcing0
        monkeypatch.setattr(A, "forcing0", lambda n, nu=A.NU: real_f(n, 2 * nu))
    elif name == "project skipped":
        monkeypatch.setattr(A, "project", lambda O, q: q)
    elif name == "pressure sign":
        real_ops = A.ops

        def ops_flip(n):
            O = dict(real_ops(n))
            O["G"] = -O["G"]
            return O
        monkeypatch.setattr(A, "ops", ops_flip)
    elif name == "A1m forcing time":
        real_step = A.Stepper.step

        def step(self, u, t, g=None):
            if self.form == "A1m" and g is not None:
                return real_step(self, u, t, lambda s: g(s - 0.5 * self.tau))
            return real_step(self, u, t, g)
        monkeypatch.setattr(A.Stepper, "step", step)
    elif name == "S-b stage time":
        real_step = A.Stepper.step

        def step(self, u, t, g=None):
            if self.form == "S-b" and g is not None:
                return real_step(self, u, t, lambda s: g(t + self.tau) if s > t + 0.5 * self.tau else g(s))
            return real_step(self, u, t, g)
        monkeypatch.setattr(A.Stepper, "step", step)
    try:
        assert not _k4_only(monkeypatch), name
    finally:
        A._OPS.clear()


def test_equivalent_mutants():
    """Two of E's survivors do not change the velocity (so no reading can see them): the analytic field of 79.5 is
    already discretely divergence-free at the points (the projection moves it by roundoff), and the pressure's sign
    (G -> -G) only flips p, which is not read; u is the same."""
    O = A.ops(12)
    w = A.w_points(12)
    assert np.abs(O["D"] @ w).max() <= 1e-13 and np.abs(A.field(12) - w).max() <= 1e-14
    O2 = dict(O)
    O2["G"] = -O["G"]
    _, AV, AT, _ = A.parts(12)
    r = np.random.default_rng(5).standard_normal(AV.shape[0])
    U1, U2 = A.Saddle(O, AV + AT, 0.01)(r), A.Saddle(O2, AV + AT, 0.01)(r)
    assert np.abs(U1 - U2).max() <= 1e-12 * np.abs(U1).max()


def test_k4_hits_unmutated(monkeypatch):
    assert _k4_only(monkeypatch)


@pytest.mark.parametrize("key,bad", [("K1", -1.0), ("K2", -1.0), ("K4", -1.0), ("S1", 1e9)])
def test_tool_lines_fail_when_violated(monkeypatch, key, bad):
    """A line set so that the true value violates it turns the row False (each line is read)."""
    monkeypatch.setitem(A.TOOL_LINES, key, bad)
    ok, _ = A.tools(verbose=False)
    assert ok[key] is False or ok[key] == False   # noqa: E712


def test_tool_k3_lines(monkeypatch):
    monkeypatch.setitem(A.TOOL_LINES, "K3_T6", (9.2e-5, 9.3e-5))
    assert A.tools(verbose=False)[0]["K3"] is False


def test_main_stops_on_a_tool_row(tmp_path, monkeypatch):
    """A failed tool row: exit 1, the record says 読まない, no run is made."""
    ok0, info0 = A.tools(verbose=False)

    def tools_bad(verbose=True):
        ok = dict(ok0)
        ok["K2"] = False
        return ok, info0
    monkeypatch.setattr(A, "tools", tools_bad)

    def no_run(*a, **k):
        raise AssertionError("a run was made after a failed tool row")
    for f in ("march", "v1_rows", "a1_rows", "a2_rows", "a3_rows", "v7_rows"):
        monkeypatch.setattr(A, f, no_run)
    out = tmp_path / "o.json"
    assert A.main([str(out)]) == 1
    res = json.load(open(out))
    assert res["word"] == "読まない（道具の行）" and res["tools"]["K2"] is False


@pytest.mark.parametrize("form", list(A.FORMS))
def test_k4_sees_forcing_time_per_form(monkeypatch, form):
    """E's force-time survivors (S-a stage 2, S-b stage time, A1m, A3): a quarter-step shift of the force in one form."""
    real_step = A.Stepper.step

    def step(self, u, t, g=None):
        if self.form == form and g is not None:
            return real_step(self, u, t, lambda s: g(s + 0.25 * self.tau))
        return real_step(self, u, t, g)
    monkeypatch.setattr(A.Stepper, "step", step)
    assert not _k4_only(monkeypatch)


# ---------------------------------------------------------------- F #581 7462783156: the V-4 rerun's validity line
def test_valid_line_formula():
    assert A.VALID_FACTOR == 10.0 and A.ROUND_PER_STEP == 1.3e-16 and A.LINES["A-5"] == 1e-12
    assert A.valid_line(64) == 1e-12                                   # the short runs keep A-5's line
    assert A.valid_line(4096) == pytest.approx(10 * 1.3e-16 * 4096)    # 5.3e-12 at the longest run
    ok, rows = A.valid_precheck([2048, 4096])
    assert ok and all(v >= 10 for v in rows.values())


def test_precheck_sees_the_old_line(monkeypatch):
    """The old line (1e-12 for every run) fails the precheck at 4096 steps: 1e-12 / (1.3e-16 x 4096) = 1.9 < 10."""
    monkeypatch.setattr(A, "valid_line", lambda steps: 1e-12)
    ok, rows = A.valid_precheck([4096])
    assert not ok and rows["4096"] < 10


def test_v4_word_uses_the_step_line():
    """A 4096-step run with momentum 1.4e-12 (the seen size) is valid now; 6e-12 (> 5.3e-12) is not."""
    r = v4_fake("s", {(32, 4096): {"mom_max": 1.4e-12, "steps": 4096}})
    for k in r:
        r[k].setdefault("steps", k[1])
    assert A.v4_word(r, "s")["word"] == "当たり"
    r[(32, 4096, "s")]["mom_max"] = 6e-12
    assert A.v4_word(r, "s")["word"] == "確かめられない（本が無効）"


def test_main_v4_stops_on_precheck(tmp_path, monkeypatch):
    ok0 = A.tools(verbose=False)
    monkeypatch.setattr(A, "tools", lambda verbose=True: ok0)
    monkeypatch.setattr(A, "valid_line", lambda steps: 1e-12)
    monkeypatch.setattr(A, "march", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    out = tmp_path / "v4.json"
    assert A.main(["--v4", str(out)]) == 1
    assert json.load(open(out))["word"].startswith("読まない")


def test_main_v4_small(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "V4_NS", (8, 10, 12))
    monkeypatch.setattr(A, "V4_STEPS", 16)
    monkeypatch.setattr(A, "V4_PREMISE", (12, 8))
    monkeypatch.setattr(A, "D_V4", {tr: {**A.D_V4[tr], 8: 1.0, 10: 1.0, 12: 1.0} for tr in ("s", "c")})
    out = tmp_path / "v4.json"
    assert A.main(["--v4", str(out)]) == 0
    res = json.load(open(out))
    assert set(res["words"]) == {"V-4 主", "V-4 対照"} and len(res["V4_runs"]) == 8


# ---------------------------------------------------------------- E #582 7462832364: main_v4's own guards
def _fake_march(calls):
    def m(n, steps, form, tr="s", nu=A.NU, keep=False):
        calls.append((n, steps, form, tr))
        D = A.D_V4[tr]
        e = D["premise_e"] if steps == A.V4_PREMISE[1] else D[n]
        return {"n": n, "steps": steps, "form": form, "tr": tr, "error": e, "div_max": 1e-15, "mom_max": 1e-15,
                "force_sum": 0.0}
    return m


@pytest.fixture
def tools_ok(monkeypatch):
    ok0 = A.tools(verbose=False)
    monkeypatch.setattr(A, "tools", lambda verbose=True: ok0)
    return ok0


def test_main_v4_runs_s_a_and_reads_each_form(tmp_path, monkeypatch, tools_ok):
    """Every V-4 run is S-a (the form D's numbers are for); the control's word comes from the control's runs."""
    calls = []
    monkeypatch.setattr(A, "march", _fake_march(calls))
    out = tmp_path / "v4.json"
    assert A.main(["--v4", str(out)]) == 0
    assert sorted(calls) == sorted((k[0], k[1], "S-a", k[2]) for k in A.v4_runs())
    res = json.load(open(out))
    assert res["words"]["V-4 主"]["word"] == res["words"]["V-4 対照"]["word"] == "当たり"
    assert res["words"]["V-4 主"]["errors"] == [A.D_V4["s"][n] for n in A.V4_NS]
    assert res["words"]["V-4 対照"]["errors"] == [A.D_V4["c"][n] for n in A.V4_NS]


def test_main_v4_control_word_from_control_runs(tmp_path, monkeypatch, tools_ok):
    calls = []
    real = _fake_march(calls)

    def m(n, steps, form, tr="s", **k):
        r = real(n, steps, form, tr)
        if tr == "c" and n == 16 and steps == A.V4_STEPS:
            r["error"] *= 1.5                      # only the control's N = 16 is off
        return r
    monkeypatch.setattr(A, "march", m)
    out = tmp_path / "v4.json"
    assert A.main(["--v4", str(out)]) == 0
    w = json.load(open(out))["words"]
    assert w["V-4 主"]["word"] == "当たり" and w["V-4 対照"]["word"] == "外れ"


def test_main_v4_keeps_an_existing_output(tmp_path, monkeypatch, tools_ok):
    monkeypatch.setattr(A, "march", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    out = tmp_path / "v4.json"
    out.write_text("keep")
    assert A.main(["--v4", str(out)]) == 1
    assert out.read_text() == "keep"


def test_main_v4_stops_on_a_tool_row(tmp_path, monkeypatch, tools_ok):
    ok, info = tools_ok
    bad = dict(ok)
    bad["K4"] = False
    monkeypatch.setattr(A, "tools", lambda verbose=True: (bad, info))
    monkeypatch.setattr(A, "march", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    out = tmp_path / "v4.json"
    assert A.main(["--v4", str(out)]) == 1
    res = json.load(open(out))
    assert res["word"].startswith("読まない") and res["tools"]["K4"] is False
