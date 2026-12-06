"""F #557 7456503742: the diagonal balancing diagnostic (prototypes/iface1d/balance.py)."""

from __future__ import annotations

import json
import os
import tempfile
import types

import numpy as np
import pytest

from prototypes.iface1d import adjoint as A
from prototypes.iface1d import adjoint_rhs as R
from prototypes.iface1d import balance as B


def check_balance():
    M = np.array([[4.0, 1.0, 0.0], [1.0, 9.0, 2.0], [0.0, 3.0, 0.0]])
    assert np.allclose(A.balance_scale(M), [0.5, 1 / 3, 1 / np.sqrt(3.0)])     # zero diagonal: the row maximum
    rng = np.random.default_rng(0)
    G = rng.standard_normal((6, 6)) + 6 * np.eye(6)
    G[0] *= 1e6                                                              # badly scaled row
    b = rng.standard_normal(6)
    assert np.allclose(A.solve_balanced(G, b), np.linalg.solve(G, b), rtol=1e-10, atol=0)
    assert B.known_answer()["ok"]


def test_balance():
    check_balance()


def test_default_unchanged():
    """balance=False (the default) is the merged #557 solve: the approved record's value (BLAS threads 1)."""
    e = A.errors_one_grid(784, 0.5, 10.0, corr=R.CORR)[("Q1c", "内部")][0]
    if os.environ.get("OPENBLAS_NUM_THREADS") == "1" or os.environ.get("OMP_NUM_THREADS") == "1":
        assert e == R.REC_707F[(0.5, 10.0)][-1]
    e1 = A.errors_one_grid(784, 0.5, 10.0, corr=R.CORR, balance=True)[("Q1c", "内部")][0]
    assert abs(e1 / e - 1) < 1e-2


def test_main_stops_on_tools(monkeypatch):
    monkeypatch.setattr(B, "known_answer", lambda: {"scale_rule": False, "same_solution": 1.0, "ok": False})
    fd, p = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        assert B.main([p]) == 1
        rec = json.load(open(p, encoding="utf-8"))
        assert "cases" not in rec
    finally:
        os.remove(p)


def test_cases_fixed():
    assert B.CASES == ((0.5, 1e3), (0.25, 1e3)) and B.NS == (528, 656, 784)


MUTANTS = [
    ("no sqrt", "    return 1.0 / np.sqrt(d)", "    return 1.0 / d"),
    ("zero diagonal kept", "    d[z] = np.abs(A[z]).max(axis=1)", "    d[z] = 1.0"),
    ("not scaled back", "    return s * np.linalg.solve(s[:, None] * A * s[None, :], s * rhs)",
     "    return np.linalg.solve(s[:, None] * A * s[None, :], s * rhs)"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutants_fail(name, old, new, monkeypatch):
    src = open(A.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mut = types.ModuleType("mut")
    mut.__file__ = A.__file__
    exec(compile(src.replace(old, new), "mut", "exec"), mut.__dict__)
    for k in ("balance_scale", "solve_balanced"):
        monkeypatch.setattr(A, k, getattr(mut, k))
    failed = False
    try:
        check_balance()
    except (Exception, pytest.fail.Exception):          # noqa: BLE001
        failed = True
    assert failed, name
