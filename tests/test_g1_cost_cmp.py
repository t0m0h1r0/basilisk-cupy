"""prototypes/g1/cost_cmp (#145 A 7527606203 ff.): the ladder's stop rules and order, the table's choice, the CD
arm's solver = advect_nonlinear's with other operators, one child, and a small end-to-end main."""

import json
import os
import shutil
import tempfile

import numpy as np
import pytest

from prototypes.g1 import advect_nonlinear as AN
from prototypes.g1 import cost_cmp as CC


class _Store:
    def __init__(self):
        self.d, self.read_back = {}, 0

    def has(self, k):
        return k in self.d

    def put(self, k, v):
        self.d[k] = v

    def get(self, k):
        return self.d[k]


def _fake(errors, order):
    """errors[(arm, n)] = a function s -> error (None: a stopped solve)."""
    def run(arm, n, s):
        order.append((arm, n, s))
        e = errors[(arm, n)](s)
        return {"arm": arm, "n": n, "s": s, "dof": 3 * n * n, "ok": e is not None, "error": e,
                "wall_s": n * n * s * 1e-3, "cpu_s": n * n * s * 2e-3, "maxrss_kb": 1000 + n, "lu_nnz": n,
                "solves": s, "its": s, "factors": s}
    return run


def _conv(sp, p, c, t=0.0):
    """A space error c (8/n)^p + a time error t (16/s)^2."""
    return lambda n: (lambda s: c * (8.0 / n) ** p + t * (16.0 / s) ** 2)


def test_ladder_stops_and_alternates(monkeypatch):
    monkeypatch.setattr(CC, "NS", (8, 12, 16, 24, 32, 48, 64))
    monkeypatch.setattr(CC, "SS", (16, 32, 64, 128, 256, 512))
    errs, order = {}, []
    for n in CC.NS:
        errs[("ccdd", n)] = _conv(None, 6, 5e-5, 1e-6)(n)
        errs[("cd", n)] = _conv(None, 4, 3.5e-3, 1e-6)(n)
    recs = CC.ladder(_fake(errs, order), _Store(), 48, log=lambda m: None)
    ns = {a: sorted({r["n"] for r in recs.values() if r["arm"] == a}) for a in CC.ARMS}
    # ccdd: 5e-5 (8/n)^6 <= 1e-6 first at n = 16 (7.7e-7 + time) -> one more N (24) and stop
    assert ns["ccdd"] == [8, 12, 16, 24]
    # cd: 3.5e-3 (8/n)^4 at 48 = 2.7e-6 > 1e-6: never reached, runs to N = 48 (64 not without --allow-64)
    assert ns["cd"] == [8, 12, 16, 24, 32, 48]
    assert CC.ladder(_fake(errs, []), _Store(), 64, log=lambda m: None) and ("cd", 64, 16) in [
        (r["arm"], r["n"], r["s"]) for r in CC.ladder(_fake(errs, []), _Store(), 64, log=lambda m: None).values()]
    # the arms alternate at each N
    first_n = [(a, n) for a, n, s in order if s == 16]
    assert first_n[:4] == [("ccdd", 8), ("cd", 8), ("ccdd", 12), ("cd", 12)]
    # per N, s stops at the first |e(s) - e(s/2)| <= 0.1 e(s)
    for a, n in [("ccdd", 8), ("cd", 24)]:
        ss = sorted(r["s"] for r in recs.values() if r["arm"] == a and r["n"] == n)
        es = [errs[(a, n)](s) for s in ss]
        assert CC.time_ok(es[-1], es[-2]) and not any(CC.time_ok(es[i], es[i - 1]) for i in range(1, len(es) - 1))


def test_ladder_stopped_solve_and_cap(monkeypatch):
    monkeypatch.setattr(CC, "NS", (8, 12))
    monkeypatch.setattr(CC, "SS", (16, 32, 64))
    errs = {("ccdd", 8): lambda s: None if s == 16 else 1e-3 + 1e-3 * (16.0 / s),
            ("cd", 8): lambda s: 1.0 + s,                       # never time-converged: to the last s
            ("ccdd", 12): lambda s: 1e-7, ("cd", 12): lambda s: 1e-7}
    order = []
    recs = CC.ladder(_fake(errs, order), _Store(), 48, log=lambda m: None)
    assert recs["ccdd_n8_s16"]["ok"] is False and "ccdd_n8_s32" in recs    # a stopped solve: the next s
    assert [s for a, n, s in order if (a, n) == ("cd", 8)] == [16, 32, 64]
    assert [s for a, n, s in order if (a, n) == ("ccdd", 12)] == [16, 32]  # equal errors: converged at s = 32


def test_choose_and_table():
    R = lambda arm, n, s, e, w, c, d=None: {"arm": arm, "n": n, "s": s, "dof": d or 3 * n * n, "ok": e is not None,  # noqa: E731
                                           "error": e, "wall_s": w, "cpu_s": c, "maxrss_kb": 2000, "lu_nnz": 1,
                                           "solves": 1, "its": 1, "factors": 1}
    recs = {"a": R("ccdd", 8, 16, 5e-5, 1.0, 5.0), "b": R("ccdd", 12, 16, 5e-6, 2.0, 1.0), "c": R("ccdd", 12, 32, 4e-6, 2.0, 9.0, 1),
            "d": R("cd", 8, 16, None, 0.1, 0.1), "e": R("cd", 16, 16, 9e-5, 3.0, 3.0)}
    assert CC.choose(recs, "ccdd", 1e-4)["n"] == 8
    assert (CC.choose(recs, "ccdd", 1e-5)["s"], CC.choose(recs, "ccdd", 1e-5)["dof"]) == (32, 1)   # tie on wall: fewer DOF
    assert CC.choose(recs, "cd", 1e-5) is None and CC.choose(recs, "cd", 1e-4)["n"] == 16          # stopped: not reaching
    reps = {"rep1_ccdd_n8_s16": dict(recs["a"], wall_s=3.0, cpu_s=1.0), "rep1_cd_n16_s16": dict(recs["e"], wall_s=1.0)}
    t = CC.table(recs, reps, {"maxrss_kb": 1500})
    row = t["0.0001"]
    assert row["ccdd"]["runs"] == 2 and row["ccdd"]["wall_med"] == 2.0 and row["ccdd"]["cpu_med"] == 3.0
    assert row["ccdd"]["maxrss_over_idle_kb"] == 500 and row["ccdd"]["same_by_cpu"] is False   # by CPU: n = 12
    assert row["cd_over_ccdd"]["wall"] == pytest.approx(2.0 / 2.0) and row["cd_over_ccdd"]["dof"] == 4.0
    assert t["1e-05"]["cd"] == {"word": "この梯子では届かない"} and "cd_over_ccdd" not in t["1e-05"]


def test_solver_equals_nl_for_ccdd():
    """The ccdd arm's Solver is advect_nonlinear's NL (bit for bit); the cd arm differs only in the operators."""
    u1, _ = AN.run(8, 8, "S-a")
    r = CC.one("ccdd", 8, 8)
    assert r["ok"] and r["error"] == float(np.abs(u1 - AN.exact(8, AN.T_END)).max())
    r2 = CC.one("cd", 8, 8)
    assert r2["ok"] and r2["error"] != r["error"] and r2["lu_nnz"] > 0 and r2["solves"] == 16


def test_child_one():
    r = CC.child("cd", 6, 4)
    assert r["arm"] == "cd" and r["ok"] and r["maxrss_kb"] > 0 and r["cpu_s"] > 0 and len(r["load_after"]) == 3
    idle = CC.child("idle", 0, 0)
    assert idle["arm"] == "idle" and idle["maxrss_kb"] > 0


def test_main_small(monkeypatch):
    monkeypatch.setattr(CC, "NS", (6, 8))
    monkeypatch.setattr(CC, "SS", (4, 8))
    monkeypatch.setattr(CC, "EPS", (1e-1, 1e-2, 1e-3))
    monkeypatch.setattr(CC, "REPEATS", 1)
    monkeypatch.setattr(CC, "tools", lambda: ({"t": True}, {}))
    monkeypatch.setenv("COST_INLINE", "1")
    d = tempfile.mkdtemp()
    try:
        out = os.path.join(d, "out.json")
        assert CC.main([os.path.join(d, "runs"), out]) == 0
        rec = json.load(open(out))
        assert set(rec["table"]) == {"0.1", "0.01", "0.001"} and set(rec["slopes"]) == {"ccdd", "cd"}
        assert rec["arms"]["cd"] == "CD（Padé 4 次）" and rec["settings"]["NS"] == [6, 8]
        assert any(k.startswith("rep1_") for k in rec["repeats"])
        assert CC.main([os.path.join(d, "runs"), out]) == 2                          # the output exists
    finally:
        shutil.rmtree(d)


def test_n64_needs_leave(monkeypatch):
    """E's 4th addition: N = 64 only with --allow-64 (the ladder's nmax), the default stops at 48."""
    assert CC.NMAX_PLAIN == 48 and CC.settings(CC.NMAX_PLAIN)["NS"][-1] == 48 and CC.settings(64)["NS"][-1] == 64
    got = []
    monkeypatch.setattr(CC, "tools", lambda: ({"t": True}, {}))
    monkeypatch.setattr(CC, "ladder", lambda runner, store, nmax, log=None: got.append(nmax) or {})
    monkeypatch.setenv("COST_INLINE", "1")
    d = tempfile.mkdtemp()
    try:
        assert CC.main([os.path.join(d, "r1"), os.path.join(d, "o1.json")]) == 0
        assert CC.main([os.path.join(d, "r2"), os.path.join(d, "o2.json"), "--allow-64"]) == 0
        assert got == [48, 64]
        assert json.load(open(os.path.join(d, "o1.json")))["not_reached_smallest"] == {"ccdd": True, "cd": True}
    finally:
        shutil.rmtree(d)


def test_tool_row_rec605_is_exact(monkeypatch):
    """The tool row compares the ccdd arm's error with the record bit for bit (a near value fails)."""
    u, _ = AN.run(6, 4, "S-a")
    e = float(np.abs(u - AN.exact(6, AN.T_END)).max())
    monkeypatch.setattr(CC, "REC_605", {"n": 6, "s": 4, "error": e})
    assert CC.tools()[0]["rec605"] is True
    monkeypatch.setattr(CC, "REC_605", {"n": 6, "s": 4, "error": e * (1 + 1e-12)})
    assert CC.tools()[0]["rec605"] is False
