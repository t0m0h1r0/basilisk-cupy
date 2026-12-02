"""#180 G2a, the floor lowered (v5c_t2_floor): the tolerances reach the runs and the reading, and the rows (i) "床を
超える／超えない" and (ii) the ratios are read from the records (synthetic records, as tests/test_v5c_t2_n128.py)."""

import os

import pytest

from prototypes.mac_v3 import v5c_t2_floor as F
from prototypes.mac_v3 import v5c_t2_n128 as M

import importlib.util  # noqa: E402

_sp = importlib.util.spec_from_file_location("tn128", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                  "test_v5c_t2_n128.py"))
TN = importlib.util.module_from_spec(_sp)                           # the synthetic writer and the region masks
_sp.loader.exec_module(TN)


def _records(d, a64, a128):
    os.makedirs(d, exist_ok=True)
    for n, a in ((64, a64), (128, a128)):
        for k in range(4):
            TN._write(d, n, k, F.TOL, a, TN._dossier(n, k, tol=F.TOL))
        TN._write(d, n, 3, F.TOL_FLOOR, a, TN._dossier(n, 3, tol=F.TOL_FLOOR))
    return d


def test_runs_use_the_lowered_tolerances(monkeypatch):
    monkeypatch.setattr(M, "TOL", M.TOL)
    monkeypatch.setattr(M, "TOL_FLOOR", M.TOL_FLOOR)
    F._set()
    tols = sorted({r[5] for r in M.runs()})
    assert tols == [1e-13, 1e-12] and len(M.runs()) == 10
    assert sum(1 for r in M.runs() if r[5] == 1e-13) == 2


def test_floor_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "TOL", M.TOL)
    monkeypatch.setattr(M, "TOL_FLOOR", M.TOL_FLOOR)
    monkeypatch.setattr(M.R, "_regions", TN._regions)
    F._set()
    d = _records(str(tmp_path / "a"), 1.0, 0.5)
    res = M.read(d, d, "fresh")
    assert not res["tool"]["T2"]["applies"] and res["tool"]["T4"]["ok"] and res["branch"][0] == "G-iia"
    rows = F.floor_rows(res)
    for reg, row in rows.items():
        assert row["64"]["floor"] == row["128"]["floor"] == "床を超える"
        assert abs(row["64"]["dt_ratios"][0] - 2.0) < 1e-6 and abs(row["grid_ratios"][0] - 2.0) < 1e-6
    d = _records(str(tmp_path / "b"), 1e-12, 1e-12)                 # a tiny dt part: under the floor
    rows = F.floor_rows(M.read(d, d, "fresh"))
    assert all(row["64"]["floor"] == "床を超えない" and row["grid_ratios"] is None for row in rows.values())


T2 = TN.T2
DT3 = T2 / (148 * 8)


def _w(d, n, k, tol, a, delta=0.0, status="DONE", shift=0.0):
    """q_k = base + a dt_k (+ delta on the floor run, + shift on every run): d_2 = a dt_3, the floor = delta."""
    import json
    import numpy as np
    r = ("T2", "P1c", "-", n, k, tol)
    base = np.random.default_rng(1).standard_normal((n, n))
    dt = T2 / (148 * 2 ** k)
    u = base + a * dt + (delta if tol == F.TOL_FLOOR else 0.0) + shift
    np.savez(os.path.join(d, M.R._name(r) + ".npz"), f=np.zeros((n, n)), u=u, v=np.zeros((n, n)), status=status,
             t_end_error=0.0, steps=148 * 2 ** k,
             time_record=json.dumps({"steps": 148 * 2 ** k, "dt": dt, "t0": 0.0, "t_measure_target": [T2 / 4, T2 / 2]}),
             dossier=json.dumps(TN._dossier(n, k, tol=tol)))


def _recs(d, mult, delta=1e-9, tol=None, shift=0.0, bad=None):
    """mult[n]: d_2 = mult[n] x delta on grid n."""
    os.makedirs(d, exist_ok=True)
    tol = F.TOL if tol is None else tol
    for n in (64, 128):
        a = mult[n] * delta / DT3
        for k in range(4):
            _w(d, n, k, tol, a, shift=shift, status="BLEW" if bad == (n, k) else "DONE")
        _w(d, n, 3, F.TOL_FLOOR, a, delta, shift=shift)
    return d


@pytest.fixture
def lowered(monkeypatch):
    monkeypatch.setattr(M, "TOL", M.TOL)
    monkeypatch.setattr(M, "TOL_FLOOR", M.TOL_FLOOR)
    monkeypatch.setattr(M.R, "_regions", TN._regions)
    F._set()


def test_the_30_floor_line_and_both_grids(tmp_path, lowered):
    """E on #521: d_2 = 20 x floor -> 床を超えない, 40 x floor -> 床を超える (a 10 x line passes both: caught);
    one grid over and the other under -> no grid ratios (an "any" mutant gives them: caught); 30_floor = 30 x floor."""
    d = _recs(str(tmp_path / "mix"), {64: 40.0, 128: 20.0})
    rows = F.floor_rows(M.read(d, d, "fresh"))
    for reg, row in rows.items():
        assert row["64"]["floor"] == "床を超える" and row["128"]["floor"] == "床を超えない", (reg, row)
        assert row["grid_ratios"] is None
        assert abs(row["64"]["30_floor"] - 30e-9) <= 1e-12 and abs(row["64"]["d2"] - 40e-9) <= 1e-12
    d = _recs(str(tmp_path / "both"), {64: 40.0, 128: 40.0})
    rows = F.floor_rows(M.read(d, d, "fresh"))
    assert all(r["64"]["floor"] == r["128"]["floor"] == "床を超える" and r["grid_ratios"] is not None for r in rows.values())


def test_old_tolerance_part_and_not_done(tmp_path, lowered):
    new = _recs(str(tmp_path / "new"), {64: 40.0, 128: 40.0}, bad=(128, 2))
    old = _recs(str(tmp_path / "old"), {64: 40.0, 128: 40.0}, tol=F.OLD_TOL, shift=1e-7)
    part = F.old_tolerance_part(new, old)
    assert len(part) == 8 and all(abs(v - 1e-7) < 1e-12 for v in part.values())
    nd = F.not_done(new)
    assert [x["run"] for x in nd] == [M.R._name(("T2", "P1c", "-", 128, 2, F.TOL))] and nd[0]["status"] == "BLEW"
