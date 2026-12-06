"""#145 G1: the minimal wall experiment (prototypes/g1/wall_t6.py, wall_t6_run.py)."""

from __future__ import annotations

import re
import types

import numpy as np
import pytest

from prototypes import opclass as O
from prototypes.g1 import wall_t6 as W
from prototypes.g1 import wall_t6_run as WR


def check_pairs():
    """The pairs: the gate reads C10 / C5 as CCD から導いた作用素; the adjoint and the slip viscosity's structure."""
    for f in ("C10", "C5"):
        assert O.classify_t6_wall(W.PAIRS[f](48))[0] == "CCD から導いた作用素", f
    for f in W.FORMS:
        n = 48
        Dy, Gy, Luy, Lvy, hc, hv = W.y_ops(n, f)
        assert np.all(hc > 0) and np.all(hv > 0)
        Mu, Mv = np.diag(hc), np.diag(hv)
        assert np.abs(Mv @ Gy + Dy.T @ Mu).max() <= 1e-9 * np.abs(Dy).max()        # G = -Mv^-1 D^T Mu (adjoint)
        S = Mu @ Luy
        assert np.abs(S - S.T).max() <= 1e-9 * np.abs(S).max()                     # symmetric in the mass
        assert np.linalg.eigvalsh(0.5 * (S + S.T)).max() <= 1e-8 * np.abs(S).max()   # non-positive
        assert np.abs(Luy @ np.ones(n)).max() <= 1e-8 * n * n                        # constants: no viscous force
    p = W.pair_l(64)
    assert np.abs(p["Hv"][:8] - np.array(WR.HV_L_D)).max() <= 1e-9                   # D (3)


def test_pairs():
    check_pairs()


def test_design_vs_table():
    T = W.load_table()
    d = W.design(10, 10)
    assert d["rank"] == 83 and d["shape"] == [331, 337] and d["residual"] <= 1e-10    # D (1) (d)
    assert abs(d["m4"] - WR.M4_D) <= WR.M4_TOL
    assert max(float(np.abs(d[k] - T[k]).max()) for k in ("alpha", "beta", "gamma")) <= WR.COEF_TOL
    assert float(np.abs(d["hv"] - T["hv"]).max()) <= 1e-9


def test_table_sha(monkeypatch, tmp_path):
    p = tmp_path / "t.json"
    p.write_bytes(open(W.TABLE, "rb").read() + b" ")
    monkeypatch.setattr(W, "TABLE", str(p))
    with pytest.raises(RuntimeError):
        W.load_table()


def test_runs_list():
    r = WR.runs()
    assert len(r) == len(set(r)) == 29
    assert ("C10", "M1", 256, 8192) in r and all(("C5", "M2", n, WR.T16) in r for n in WR.NS)
    assert sorted({k[0] for k in r}) == ["C10", "C5", "L"]


def test_pred_lines_match_constants():
    """#422 7457086203: the numbers in A's text equal the constants the reading uses."""
    a = {k: v["A"] for k, v in WR.PRED.items()}
    assert all(set(v) == {"D", "A"} for v in WR.PRED.values())
    assert "[%g, %g]" % WR.K3_BAND in a["K3"] and "[%g, %g]" % WR.K3_CONTROL in a["K3"]
    assert "PREMISE = %g" % WR.PREMISE in a["K3"]
    assert "[%g, %g]" % WR.K4_BAND in a["K4"]
    assert "K5_LINE[128] = %g" % WR.K5_LINE[128] in a["K5"] and "K5_LINE[256] = %g" % WR.K5_LINE[256] in a["K5"]
    nums = [float(x) for x in re.findall(r"(\d+e-\d+)", a["K1"])]
    assert sorted(set(nums)) == sorted(set(WR.LINE_W.values()))


def _fake(e_main, e_ctrl, div=0.0, prem_d=0.0, time_ratio=4.0):
    R = {}
    for form, e in (("C10", e_main), ("L", e_ctrl)):
        for sol in ("M1", "M2"):
            for n, x in zip(WR.NS, e):
                R[(form, sol, n, WR.T16)] = {"error": x, "div_max": div, "field": (np.zeros((2, 2)), np.zeros((2, 2)))}
        for i, s in enumerate(WR.TIME_STEPS):
            f = np.full((2, 2), 1.0 / time_ratio ** i)
            R[(form, "M1", 64, s)] = {"error": 1.0, "div_max": div, "field": (f, f)}
    R[("C10", "M1", 256, 8192)] = {"error": e_main[-1], "div_max": div,
                                   "field": (np.full((2, 2), 3 * prem_d), np.zeros((2, 2)))}
    for n, x in zip(WR.NS, e_main):
        R[("C5", "M2", n, WR.T16)] = {"error": x, "div_max": div, "field": (np.zeros((2, 2)), np.zeros((2, 2)))}
    return R


def check_words():
    main = [6.6e-5 * 2 ** (-4.5 * i) for i in range(4)]
    ctrl = [9.8e-4 * 2 ** (-2.0 * i) for i in range(4)]
    amp = {("C10", WR.T16): 0.9999, ("L", WR.T16): 0.9999}
    W_ = lambda R, a=amp: {k: v["word"] for k, v in WR.words(R, a).items() if v and "word" in v}   # noqa: E731
    w = W_(_fake(main, ctrl))
    assert all(w[k] == "当たり" for k in ("K1", "K2", "K3_C10_M1", "K3_C10_M2", "K3_L_M1", "K3_L_M2", "K4_C10",
                                          "K4_L", "K5_M1", "K5_M2")), w
    hi = [6.6e-5 * 2 ** (-5.4 * i) for i in range(4)]                       # slopes 5.4 > 5.3
    assert W_(_fake(hi, ctrl))["K3_C10_M1"] == "外れ"
    lo = [6.6e-5 * 2 ** (-3.5 * i) for i in range(4)]
    assert W_(_fake(lo, ctrl))["K3_C10_M1"] == "外れ"
    ok_edge = [6.6e-5 * 2 ** (-5.29 * i) for i in range(4)]
    assert W_(_fake(ok_edge, ctrl))["K3_C10_M1"] == "当たり"
    first_bad = [main[0] * 100] + main[1:]                                  # only the last two pairs are read
    assert W_(_fake(first_bad, ctrl))["K3_C10_M1"] == "当たり"
    c2 = [9.8e-4 * 2 ** (-2.4 * i) for i in range(4)]
    assert W_(_fake(main, c2))["K3_L_M1"] == "外れ"
    assert W_(_fake(main, ctrl, div=1e-11))["K1"] == "外れ"
    assert W_(_fake(main, ctrl, div=1e-11))["K3_C10_M1"] == "確かめられない（本が無効）"
    assert W_(_fake(main, ctrl, prem_d=main[-1] * 0.011))["K3_C10_M1"] == "確かめられない（時間の誤差）"
    assert W_(_fake(main, ctrl, prem_d=main[-1] * 0.009))["K3_C10_M1"] == "当たり"
    assert W_(_fake(main, ctrl, time_ratio=5.0))["K4_C10"] == "外れ"
    assert W_(_fake(main, ctrl, time_ratio=3.2))["K4_C10"] == "外れ"
    assert W_(_fake(main, ctrl), {("C10", WR.T16): 1.0 + 1e-9})["K2"] == "外れ"
    near = [ctrl[i] * (0.011 if i == 2 else 0.001) for i in range(4)]       # N = 128 over its line 0.01
    assert W_(_fake(near, ctrl))["K5_M1"] == "外れ"
    near = [ctrl[i] * (0.009 if i == 2 else 0.0021 if i == 3 else 0.001) for i in range(4)]
    assert W_(_fake(near, ctrl))["K5_M1"] == "外れ"
    R = _fake(main, ctrl)
    del R[("C10", "M1", 128, WR.T16)]
    w = W_(R)
    assert w["K1"] == "確かめられない（欠け）" and w["K3_C10_M1"] == "確かめられない（本が欠けている）"
    assert WR.words(_fake(main, ctrl), amp)["C5"]["word"] == "記録"


def test_words():
    check_words()


def test_gate_under_main():
    """#566's lesson: the gate finds wall_pair_c10 under its module name (the run is python -m)."""
    src = open(W.__file__, encoding="utf-8").read()
    mod = types.ModuleType("__main__")
    mod.__file__ = W.__file__
    exec(compile(src, W.__file__, "exec"), mod.__dict__)
    assert mod.wall_pair_c10.__module__ == "__main__"
    assert mod._wall_entry().__module__ == "prototypes.g1.wall_t6"


MUTANTS = [
    (WR, "K3 band upper", "K3_BAND = (3.6, 5.3)", "K3_BAND = (3.6, 5.5)"),
    (WR, "K3 first pair read", "for x in s[1:]) else \"外れ\"", "for x in s) else \"外れ\""),
    (WR, "premise ignored", "            elif not prem[\"ok\"]:\n", "            elif False:\n"),
    (WR, "K5 N=256 line", "K5_LINE = {128: 0.01, 256: 0.002}", "K5_LINE = {128: 0.01, 256: 0.003}"),
    (WR, "K2 tolerance", "max(amp.values()) <= 1 + 1e-10", "max(amp.values()) <= 1 + 1e-8"),
    (WR, "K4 band", "K4_BAND = (3.3, 4.7)", "K4_BAND = (3.1, 4.7)"),
    (WR, "div ignored", "if r[\"div_max\"] > LINE_W[k[2]])", "if False)"),
    (W, "mirror sign", "Dd[n - 1 - i] += -a[i, r] * I[n - r]", "Dd[n - 1 - i] += a[i, r] * I[n - r]"),
    (W, "wall vertices' stress kept (not slip)", "    Luy = Dy @ Gy ", "    Luy = Ddiv @ Ggr "),
    (W, "L weights from T rows 0..N", "    Hv = T[1:n].sum(axis=0)", "    Hv = T.sum(axis=0)"),
]


@pytest.mark.parametrize("mod,name,old,new", MUTANTS, ids=[m[1] for m in MUTANTS])
def test_mutants_fail(mod, name, old, new, monkeypatch):
    src = open(mod.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mut = types.ModuleType("mut_wall")
    mut.__file__ = mod.__file__
    exec(compile(src.replace(old, new), "mut_wall", "exec"), mut.__dict__)
    for k in list(vars(mod)):
        if not k.startswith("__") and k in mut.__dict__:
            monkeypatch.setattr(mod, k, mut.__dict__[k])
    failed = False
    for fn in (check_pairs, check_words, test_pred_lines_match_constants):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name
