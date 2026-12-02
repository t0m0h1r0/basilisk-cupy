"""#180 G2a KAf diagnosis: the small-step transport (n calls of dt/n, the same as one call when n = 1, refused when dt/h is
not an integer), the tool row T5's count, the questions q1 / q2 and the branch K-i..K-iv on synthetic records."""

import importlib.util
import itertools
import json
import os

import numpy as np
import pytest

from prototypes.mac_v3 import v5c_t2_kaf as K
from prototypes.mac_v3 import v5c_t2_n128 as M
from prototypes.mac_v3.substep_transport import SubstepTransport

_sp = importlib.util.spec_from_file_location("tn128", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                  "test_v5c_t2_n128.py"))
TN = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(TN)


class Rec:
    carry = "KA"

    def __init__(self):
        self.dts = []

    def step(self, f, u, v, cu, cv, dt):
        self.dts.append(dt)
        return f + dt, u, v


def test_substep_transport():
    inner = Rec()
    T = SubstepTransport(inner, 0.25)
    f, _, _ = T.step(0.0, 1, 2, None, None, 1.0)
    assert inner.dts == [0.25] * 4 and abs(f - 1.0) < 1e-15 and T.carry == "KA" and T.calls == 4
    inner2 = Rec()
    SubstepTransport(inner2, 1.0).step(0.0, 1, 2, None, None, 1.0)
    assert inner2.dts == [1.0]
    with pytest.raises(ValueError):
        SubstepTransport(Rec(), 0.3).step(0.0, 1, 2, None, None, 1.0)
    assert all(abs(K.T2 / (148 * 2 ** k) / K.H_FIX - 64 / 2 ** k) < 1e-9 for k in range(4))   # 64, 32, 16, 8 per step


def _cell(q1, q2):
    return {"q1": q1, "q2": q2}


def test_branch_exhaustive():
    seen = set()
    for vals in itertools.product([(True, True), (True, False), (False, True), (False, False)], repeat=4):
        q = {reg: {n: _cell(*vals[2 * i + j]) for j, n in enumerate(("32", "64"))} for i, reg in enumerate(K.KEY_REGIONS)}
        for tools in (True, False):
            b, w = K.branch(q, tools)
            assert b in ("K-i", "K-ii", "K-iii", "K-iv") and w
            seen.add(b)
            if not tools:
                assert b == "K-i"
    assert seen == {"K-i", "K-ii", "K-iii", "K-iv"}
    assert K.branch({"重い相の内部": None, "帯": {}}, True)[0] == "K-i"


def _recs(d, ka_scale, dt_power):
    """q_k = base + a dt_k^p: p = 1 -> ratio 2, p = 2 -> ratio 4."""
    os.makedirs(d, exist_ok=True)
    for n in (32, 64):
        for k, tol in [(0, 1e-10), (1, 1e-10), (2, 1e-10), (3, 1e-10), (3, 1e-11)]:
            r = ("T2", "P1c", "-", n, k, tol)
            base = np.random.default_rng(1).standard_normal((n, n))
            dt = K.T2 / (148 * 2 ** k)
            u = base + ka_scale * dt ** dt_power + (1e-15 if tol < 1e-10 else 0.0)
            np.savez(os.path.join(d, M.R._name(r) + ".npz"), f=np.zeros((n, n)), u=u, v=np.zeros((n, n)), status="DONE",
                     t_end_error=0.0, steps=148 * 2 ** k,
                     time_record=json.dumps({"steps": 148 * 2 ** k, "dt": dt, "t0": 0.0,
                                             "t_measure_target": [K.T2 / 4, K.T2 / 2]}),
                     dossier=json.dumps(TN._dossier(n, k, tol=tol)))
            json.dump({"transport_calls": 9472}, open(os.path.join(d, M.R._name(r) + ".calls.json"), "w"))
    return d


@pytest.fixture
def kaf(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "NS", M.NS)
    monkeypatch.setattr(M, "RATIO", M.RATIO)
    monkeypatch.setattr(M.R, "_regions", TN._regions)
    K._set()
    ka1 = {"T2": {"regions": {reg: {"differences": [[1.0, 0.5, 0.25], [1.0, 0.5, 0.25]]} for reg in M.REGIONS}}}
    p = tmp_path / "ka1.json"
    p.write_text(json.dumps(ka1))
    return str(p)


def test_read_branches(tmp_path, kaf):
    dt0 = K.T2 / 148
    r = K.read(_recs(str(tmp_path / "q"), 0.01 / dt0 ** 2, 2), kaf)        # ratio 4, d_0 = 0.0075 << 1/7
    assert r["kaf_branch"][0] == "K-ii", (r["kaf_branch"], r["kaf"]["questions"])
    r = K.read(_recs(str(tmp_path / "l"), 2.0 / dt0, 1), kaf)              # ratio 2, d_0 = 1.0: as KA1
    assert r["kaf_branch"][0] == "K-iii"
    d = _recs(str(tmp_path / "c"), 0.01 / dt0 ** 2, 2)
    json.dump({"transport_calls": 100}, open(os.path.join(d, M.R._name(("T2", "P1c", "-", 64, 2, 1e-10)) + ".calls.json"), "w"))
    r = K.read(d, kaf)
    assert not r["tool"]["T5"]["ok"] and r["kaf_branch"][0] == "K-i"


def test_q1_reads_d0_d1_alone_near_the_floor():
    """C on #525: with d_2 under 10 x the floor, d_1/d_2 (noise) is not used; above it, both ratios are."""
    regs = {reg: {"differences": {"32": [1.6e-4, 4.0e-5, 4.0e-6], "64": [1.6e-4, 4.0e-5, 4.0e-6]},
                  "floors": {"32": 1e-6, "64": 1e-6}} for reg in M.REGIONS}
    ka1 = {reg: {"32": [2e-3, 1e-3, 5e-4], "64": [2e-3, 1e-3, 5e-4]} for reg in M.REGIONS}
    q = K.questions(regs, ka1)                                    # d_1/d_2 = 10 (out of the line), d_2 = 4 x floor
    assert all(q[r][n]["d2_under_10_floor"] and q[r][n]["q1"] and q[r][n]["ratios_used"] == 1
               for r in K.KEY_REGIONS for n in ("32", "64"))
    for reg in M.REGIONS:
        regs[reg]["floors"] = {"32": 1e-8, "64": 1e-8}             # d_2 = 400 x floor: both ratios are read
    q = K.questions(regs, ka1)
    assert all((not q[r][n]["d2_under_10_floor"]) and (not q[r][n]["q1"]) for r in K.KEY_REGIONS for n in ("32", "64"))
