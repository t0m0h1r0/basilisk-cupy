"""#180 G2a, the density ratio 10 diagnosis (v5c_t2_rho10): the ratio reaches the runs, the branch R-i..R-iv is exhaustive
and in the stated order, and the reading on synthetic records (q = base + a dt) gives the fixed branches."""

import importlib.util
import itertools
import json
import os

import numpy as np
import pytest

from prototypes.mac_v3 import v5c_t2_n128 as M
from prototypes.mac_v3 import v5c_t2_rho10 as R10

_sp = importlib.util.spec_from_file_location("tn128", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                  "test_v5c_t2_n128.py"))
TN = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(TN)
T2 = TN.T2
CLASSES = ["(0)", "(a)", "残る", "定まらない", "床より小さい", "確かめられない（門）", "領域が小さい"]


@pytest.fixture
def rho10(monkeypatch):
    monkeypatch.setattr(M, "NS", M.NS)
    monkeypatch.setattr(M, "RATIO", M.RATIO)
    monkeypatch.setattr(M.R, "_regions", TN._regions)
    R10._set()


def test_branch_exhaustive():
    seen = set()
    for combo in itertools.product(CLASSES, repeat=3):
        for tools in (True, False):
            b, w = R10.branch(dict(zip(M.REGIONS, combo)), tools)
            assert b in ("R-i", "R-ii", "R-iii", "R-iv") and w
            seen.add(b)
            if not tools or any(x in ("定まらない", "確かめられない（門）", "領域が小さい") for x in combo):
                assert b == "R-i"
    assert seen == {"R-i", "R-ii", "R-iii", "R-iv"}
    r = lambda h, l, b: dict(zip(M.REGIONS, (h, l, b)))           # noqa: E731
    assert R10.branch(r("(a)", "(0)", "床より小さい"), True)[0] == "R-ii"
    assert R10.branch(r("残る", "床より小さい", "残る"), True)[0] == "R-iii"
    assert R10.branch(r("(a)", "残る", "(a)"), True)[0] == "R-iv"
    assert R10.branch(r("床より小さい", "床より小さい", "床より小さい"), True)[0] == "R-iv"


def test_the_ratio_reaches_y5_run(tmp_path, rho10, monkeypatch):
    import prototypes.mac_v3.stage1 as S1
    seen = {}

    def fake(**kw):
        seen.update(kw)
        n = kw["n"]
        return {"status": "DONE", "t_end_error": 0.0, "time_record": {}, "dossier": {},
                "fields": (np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n)))}
    monkeypatch.setattr(S1, "y5_run", lambda **kw: fake(**kw))
    assert sorted({r[3] for r in M.runs()}) == [32, 64] and len(M.runs()) == 10
    M._do((str(tmp_path), M.runs()[0]))
    assert seen["ratio"] == 10.0 and seen["uniform_mu"] is True and seen["n_steps"] == 148


def _recs(d, a32, a64):
    os.makedirs(d, exist_ok=True)
    for n, a in ((32, a32), (64, a64)):
        for k in range(4):
            TN._write(d, n, k, 1e-10, a, TN._dossier(n, k))
        TN._write(d, n, 3, 1e-11, a, TN._dossier(n, 3, tol=1e-11))
    return d


def test_read_branches(tmp_path, rho10):
    r = R10.read(_recs(str(tmp_path / "a"), 1.0, 0.5))          # the dt coefficient halves with h: (a) everywhere
    assert r["rho10_branch"][0] == "R-ii" and set(r["rho10"]["classes"].values()) == {"(a)"}
    assert all(abs(v["32"][0] - 2.0) < 1e-6 for v in r["rho10"]["dt_ratios"].values())
    r = R10.read(_recs(str(tmp_path / "b"), 1.0, 1.0))          # the same coefficient: (b) everywhere
    assert r["rho10_branch"][0] == "R-iii" and set(r["rho10"]["classes"].values()) == {"残る"}
    d = _recs(str(tmp_path / "c"), 1.0, 0.5)
    TN._write(d, 64, 2, 1e-10, 0.5, TN._dossier(64, 2, scheme__form="P1b"))
    assert R10.read(d)["rho10_branch"][0] == "R-i"              # the gate refuses
