"""#180 G2a, the floor lowered (v5c_t2_floor): the tolerances reach the runs and the reading, and the rows (i) "床を
超える／超えない" and (ii) the ratios are read from the records (synthetic records, as tests/test_v5c_t2_n128.py)."""

import os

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
