"""#145 F ((b) the smooth-density stage; D's #518 86.1 (b) / 86.3, head 95f06b3; #518 7464296278):
prototypes/g1/density_smooth.py -- the tool rows (and what they see), D's numbers copied, the words at their edges, the
stops, and main to its end."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")

from prototypes.g1 import advect_steady as AS   # noqa: E402
from prototypes.g1 import density_smooth as S   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def tools_ok():
    return S.tools(verbose=False)


def test_tools_all_true(tools_ok):
    ok, info = tools_ok
    assert all(ok.values()), (ok, info)


def test_tools_in_launch_form():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH", "")) if p))
    r = subprocess.run([sys.executable, "-m", "prototypes.g1.density_smooth", "--tools"], capture_output=True, text=True,
                       cwd=ROOT, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "K1=True K2=True S1=True G1=True G2=True G3=True" in r.stdout


def test_copy_of_d_numbers():
    d = {k: v["D"] for k, v in S.PRED.items()}
    assert "0.991・0.992・0.984・0.983" in d["B-0"] and S.D_B0 == {(3.0, 8): 0.991, (3.0, 16): 0.992, (10.0, 8): 0.984,
                                                                (10.0, 16): 0.983}
    assert "≥ 0.9" in d["B-0"] and S.LINES["B-0"] == 0.9
    assert "≤ 1e-12" in d["B-1"] and S.LINES["B-1"] == 1e-12
    assert "・".join("%.3e" % S.D_B2C[k] for k in S.RUNS) in d["B-2"]
    assert "≤ 1e-10" in d["B-2"] and "0.5〜2" in d["B-2"] and S.LINES["B-2"] == 1e-10 and S.LINES["B-2c"] == (0.5, 2.0)
    assert "・".join("%.3e" % S.D_B3C[k] for k in S.RUNS) in d["B-3"] and S.LINES["B-3"] == 1e-10
    assert "製造解の t = 0" in d["B-3"] and "時刻 n" in d["B-3"]
    assert "≤ 1e-10" in d["B-4"] and S.LINES["B-4"] == 1e-10
    for ratio in (3.0, 10.0):
        for arr, v in S.D_B5[ratio].items():
            assert "・".join("%.4e" % x for x in v) in d["B-5"], (ratio, arr)
    assert "[3.7, 4.3]" in d["B-5"] and "0.9〜1.1" in d["B-5"] and S.LINES["B-5"] == {"ratio": (3.7, 4.3), "value": (0.9, 1.1)}
    assert S.RUNS == ((3.0, 8), (3.0, 16), (10.0, 8), (10.0, 16)) and S.B5_STEPS == (8, 16, 32, 64)
    assert S.N_B == 12 and S.MU == 0.05 and S.W == (1.0, 0.5) and S.ARRS == ("A1m", "A3", "A2:S-b") and S.D_HEAD == "95f06b3"
    assert S.TOOL_LINES == {"K1": 1e-9, "S1": 1e-6} and (S.K1_N, S.K1_STEPS) == (8, 4)
    for (ratio, st), want in S.K2_ROWS.items():            # K2's values are D's table's
        assert S.D_B0[(ratio, st)] == want["B-0"] and S.D_B2C[(ratio, st)] == want["B-2"] and S.D_B3C[(ratio, st)] == want["B-3"]
    assert S.K2_ROWS[(3.0, 8)]["B-4"] == -2.70e-07 and S.K2_ROWS[(10.0, 8)]["B-4"] == -1.24e-06
    assert "−2.70e-07・−1.70e-08・−1.24e-06・−7.79e-08" in d["B-4"]
    assert S.K2_TOL == {"B-0": 5e-3, "B-2": 1e-3, "B-3": 1e-3, "B-4": 5e-3}


# ---------------------------------------------------------------- what K1 sees (through the real tools())
@pytest.mark.parametrize("name", ["transport sign", "forcing viscosity", "mass not advanced", "A3 force time",
                                  "A2 analytic mass at step start", "A1m weights"])
def test_k1_sees_the_mutants(monkeypatch, name):
    if name == "transport sign":
        real = AS.adv
        monkeypatch.setattr(AS, "adv", lambda O, F, form: (-real(O, F, form) if form == "s" else real(O, F, form)))
    elif name == "forcing viscosity":
        real_f = S.forcing
        monkeypatch.setattr(S, "forcing", lambda n, t, c, mu: real_f(n, t, c, 2 * mu))
    elif name == "mass not advanced":
        real_init = S.Run.__init__

        def init(self, *a):
            real_init(self, *a)
            self.m = [self.m[0]] * len(self.m)
        monkeypatch.setattr(S.Run, "__init__", init)
    elif name == "A3 force time":
        real_mid = S.Run._mid

        def mid(self, k, u, mu, force):
            if mu == 0.0 and force:
                real_force = S.forcing
                monkeypatch.setattr(S, "forcing", lambda n, t, c, m: real_force(n, t + 0.25 * self.tau, c, m))
                try:
                    return real_mid(self, k, u, mu, force)
                finally:
                    monkeypatch.setattr(S, "forcing", real_force)
            return real_mid(self, k, u, mu, force)
        monkeypatch.setattr(S.Run, "_mid", mid)
    elif name == "A2 analytic mass at step start":
        real_rho = S.rho_pts
        monkeypatch.setattr(S.Run, "_a2", lambda self, k, u, force, tab="S-b": _a2_frozen(self, k, u, force, tab, real_rho))
    elif name == "A1m weights":
        real_mid = S.Run._mid

        def mid(self, k, u, mu, force):
            m1 = self.m[k + 1]
            self.m[k + 1] = self.m[k]
            try:
                return real_mid(self, k, u, mu, force)
            finally:
                self.m[k + 1] = m1
        monkeypatch.setattr(S.Run, "_mid", mid)
    assert not S.tools(verbose=False)[0]["K1"], name


def _a2_frozen(self, k, u, force, tab, real_rho):
    """A2 with the density frozen at the step's start (a wrong stage density)."""
    t0 = k * self.tau
    saved = S.rho_pts
    try:
        S.rho_pts = lambda n, t, c: real_rho(n, t0, c)
        return _A2_REAL(self, k, u, force, tab)
    finally:
        S.rho_pts = saved


_A2_REAL = S.Run._a2


def test_tool_lines_are_read(monkeypatch):
    monkeypatch.setitem(S.TOOL_LINES, "K1", -1.0)
    monkeypatch.setitem(S.TOOL_LINES, "S1", 1e9)
    ok = S.tools(verbose=False)[0]
    assert not ok["K1"] and not ok["S1"]


# ---------------------------------------------------------------- words on synthetic rows
def rr_fake():
    rr = {}
    for k in S.RUNS:
        rr[k] = {"B-0": S.D_B0[k], "B-1": 1e-16}
        for arr in S.ARRS:
            rr[k][arr] = {"B-2": 6e-15, "B-3": 1e-16, "B-4": 1e-15}
        rr[k]["A2:S-b"].update({"B-2": S.D_B2C[k], "B-3": S.D_B3C[k], "B-4": -1e-7})
    return rr


def b5_fake():
    out = {}
    for ratio in (3.0, 10.0):
        out[ratio] = {"mmin": [0.99] * 4}
        for arr in S.ARRS:
            v = list(S.D_B5[ratio][arr])
            out[ratio][arr] = {"diffs": v, "ratios": [v[0] / v[1], v[1] / v[2]]}
    return out


def test_words_hit():
    w = S.words(rr_fake(), b5_fake())
    for k in ("B-0", "B-1", "B-2", "B-2 対照", "B-3", "B-4", "B-5"):
        assert w[k]["word"] == "当たり", k
    assert w["B-3 対照（記録）"]["word"] == "記録"


@pytest.mark.parametrize("edit,key,word", [
    (lambda rr, b5: rr[(3.0, 8)].update({"B-1": 2e-12}), "B-1", "外れ"),
    (lambda rr, b5: rr[(10.0, 16)]["A3"].update({"B-2": 2e-10}), "B-2", "外れ"),
    (lambda rr, b5: rr[(10.0, 16)]["A1m"].update({"B-3": 2e-10}), "B-3", "外れ"),
    (lambda rr, b5: rr[(3.0, 16)]["A2:S-b"].update({"B-4": 2e-10}), "B-4", "外れ"),
    (lambda rr, b5: rr[(3.0, 16)]["A1m"].update({"B-4": 2e-10}), "B-4", "外れ"),
    (lambda rr, b5: rr[(3.0, 8)]["A2:S-b"].update({"B-2": S.D_B2C[(3.0, 8)] * 2.1}), "B-2 対照", "外れ"),
    (lambda rr, b5: rr[(3.0, 8)]["A2:S-b"].update({"B-2": S.D_B2C[(3.0, 8)] * 0.49}), "B-2 対照", "外れ"),
    (lambda rr, b5: rr[(3.0, 8)].update({"B-0": 0.89}), "B-0", "外れ"),
    (lambda rr, b5: b5[3.0]["A3"].update({"ratios": [4.4, 4.0]}), "B-5", "外れ"),
    (lambda rr, b5: b5[10.0]["A2:S-b"]["diffs"].__setitem__(2, S.D_B5[10.0]["A2:S-b"][2] * 1.11), "B-5", "外れ"),
])
def test_words_edges(edit, key, word):
    rr, b5 = rr_fake(), b5_fake()
    edit(rr, b5)
    assert S.words(rr, b5)[key]["word"] == word


def test_b0_gates_the_main_rows():
    """A run whose mass ratio is below 0.9 is not read for (A1m) / (A3) (its bad rows do not count)."""
    rr = rr_fake()
    rr[(10.0, 8)]["B-0"] = 0.5
    rr[(10.0, 8)]["A3"]["B-3"] = 1.0
    rr[(10.0, 8)]["B-1"] = 1.0
    w = S.words(rr, b5_fake())
    assert w["B-0"]["word"] == "外れ" and w["B-3"]["word"] == "当たり" and w["B-1"]["word"] == "当たり"
    assert w["B-3"]["not_read"] == ["10_8"]
    b5 = b5_fake()
    b5[10.0]["mmin"][3] = 0.5
    b5[10.0]["A3"]["ratios"] = [9.0, 9.0]
    w = S.words(rr_fake(), b5)
    assert w["B-5"]["word"] == "当たり" and w["B-5"]["per"]["10_A3"]["ok"] is None


# ---------------------------------------------------------------- the real pieces
def test_constraint_mass_and_uniform_flow():
    r = S.Run(8, 3.0, S.MU, 2)
    u = AS.u_exact(8, 0.0)
    for arr in S.ARRS:
        u1 = r.step(arr, 0, u, force=True)
        assert np.abs(r.O["D"] @ u1).max() <= 1e-12, arr
    assert abs(r.m[-1].sum() - r.m[0].sum()) <= 1e-12 * r.m[0].sum()


def test_main_to_the_end_small(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "N_B", 8)
    monkeypatch.setattr(S, "RUNS", ((3.0, 2), (10.0, 2)))
    monkeypatch.setattr(S, "B5_STEPS", (2, 4, 8, 16))
    monkeypatch.setattr(S, "D_B2C", {(3.0, 2): 1.0, (10.0, 2): 1.0})
    monkeypatch.setattr(S, "D_B3C", {(3.0, 2): 1.0, (10.0, 2): 1.0})
    monkeypatch.setattr(S, "K2_ROWS", {})                  # K2's D values are for N = 12 (read in test_tools_all_true)
    out = tmp_path / "o.json"
    assert S.main([str(out)]) == 0
    res = json.load(open(out))
    for k in ("B-0", "B-1", "B-2", "B-2 対照", "B-3", "B-4", "B-5"):
        assert isinstance(res["words"][k]["word"], str) and res["words"][k]["word"], k
    assert res["words"]["B-5"]["word"] in ("当たり", "外れ") and len(res["words"]["B-5"]["per"]) == 6   # B-5 is read
    assert S.main([str(out)]) == 1


def test_main_stops_on_a_tool_row(tmp_path, monkeypatch, tools_ok):
    ok, info = tools_ok
    bad = dict(ok)
    bad["K1"] = False
    monkeypatch.setattr(S, "tools", lambda verbose=True: (bad, info))
    for f in ("run_rows", "b5_rows"):
        monkeypatch.setattr(S, f, lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    out = tmp_path / "o.json"
    assert S.main([str(out)]) == 1
    assert json.load(open(out))["word"].startswith("読まない")


def test_main_keeps_an_existing_output(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "tools", lambda verbose=True: (_ for _ in ()).throw(AssertionError("ran")))
    out = tmp_path / "o.json"
    out.write_text("keep")
    assert S.main([str(out)]) == 1 and out.read_text() == "keep"


# ---------------------------------------------------------------- E #584 7464404033
@pytest.mark.parametrize("q,mut", [("B-4", lambda g: abs(g)), ("B-3", lambda g: g * 12.0), ("B-2", lambda g: g * 1.01),
                                   ("B-0", lambda g: 1.0)])
def test_k2_sees_quantity_errors(monkeypatch, q, mut):
    """A wrong reading quantity (sign dropped, no normalisation, scaled, the max for the min) turns K2 False."""
    real = S.b2_b3_b4
    if q == "B-0":
        real_init = S.Run.__init__

        def init(self, *a):
            real_init(self, *a)
            self.mmin = mut(self.mmin)
        monkeypatch.setattr(S.Run, "__init__", init)
    else:
        i = ("B-2", "B-3", "B-4").index(q)

        def f(r, arr):
            v = list(real(r, arr))
            v[i] = mut(v[i])
            return tuple(v)
        monkeypatch.setattr(S, "b2_b3_b4", f)
    assert not S.tools(verbose=False)[0]["K2"]


class _FakeRun:
    """A run whose step changes only the y-momentum (mass 1): B-3 must see it (both components are read)."""

    def __init__(self, n=4):
        self.n, self.steps, self.O = n, 1, AS.ops(n)

    def mass_at(self, arr, k):
        return np.ones(2 * self.n * self.n)

    def step(self, arr, k, u, force=False):
        m2 = self.n * self.n
        out = np.array(u, dtype=float, copy=True)
        if out.ndim == 1:
            out[m2:] += 0.1
        return out


def test_b3_reads_both_components_and_normalises():
    r = _FakeRun()
    m2 = r.n * r.n
    u = AS.u_exact(r.n, 0.0)
    b3 = S.b2_b3_b4(r, "x")[1]
    want = abs(0.1 * m2) / (np.sqrt(m2) * np.sqrt(float((u * u).sum())))
    assert abs(b3 / want - 1) <= 1e-12


def test_b3_word_sees_a3_only():
    rr = rr_fake()
    rr[(3.0, 16)]["A3"]["B-3"] = 2e-10
    assert S.words(rr, b5_fake())["B-3"]["word"] == "外れ"


def test_b5_reads_the_control_when_b0_fails():
    b5 = b5_fake()
    b5[3.0]["mmin"][0] = 0.5
    b5[3.0]["A2:S-b"]["ratios"] = [5.0, 5.0]
    w = S.words(rr_fake(), b5)
    assert w["B-5"]["per"]["3_A2:S-b"]["ok"] is False and w["B-5"]["word"] == "外れ"
    assert w["B-5"]["per"]["3_A1m"]["ok"] is None and w["B-5"]["per"]["3_A3"]["ok"] is None
