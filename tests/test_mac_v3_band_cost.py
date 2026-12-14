"""prototypes/mac_v3/band_cost (G2 T-a, B #482 7688041676, E #482 7687969699 / 7688071090): the LU counting wrapper, the
counting model, the tool rows T-b / G8 and main to the record on a reduced real setting (d from the written end states =
the march's own sequence; the factorisations = 2 / C per period)."""

import json
import os
import shutil
import tempfile

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from prototypes.mac_v3 import band_c1 as BC
from prototypes.mac_v3 import band_cost as K


def test_count_wraps_splu_and_restores():
    real = spla.splu
    M = sp.csc_matrix(np.array([[4.0, 1.0], [1.0, 3.0]]))
    with K._Count() as c:
        lu = spla.splu(M)
        assert np.allclose(lu.solve(np.array([1.0, 2.0])), np.linalg.solve(M.toarray(), [1.0, 2.0]))
        spla.splu(sp.csc_matrix(np.eye(3)))
    assert spla.splu is real
    assert (c.n, c.unknowns, c.sizes) == (2, 5, [2, 3]) and c.nnz >= 5


def test_model_cost():
    assert K.model_cost("P", 0.25, 0.0) == {"G": 8.0, "L": 0.0}
    assert K.model_cost("Q8", 0.03125, 8.0) == {"G": 64.0, "L": 512.0}
    assert K.model_cost("A1", 0.03125, 1.1875) == {"G": 64.0, "L": 76.0}


def test_tool_rows_tb_g8():
    rel, s, over = K.tool_tb()
    assert rel < 1e-3 and abs(s - 2.0) < 0.05 and 0.0 < over < 1.0
    good, bad = K.tool_g8()
    assert good < 0.1 * bad                                     # E's numbers: 1.5e-3 vs 3.9e-2


def test_richardson_and_slope_known():
    assert K.richardson(np.array([1.0 + 4.0]), np.array([1.0 + 1.0]), 2.0)[0] == pytest.approx(1.0)
    assert K.slope(4.0, 1.0) == pytest.approx(2.0)


def test_rec_d_keys():
    for f in K.FORMS:
        d = K.rec_d(f)
        assert len(d) == 12 and all(len(v) == 3 for v in d.values()) and "1000_L_2/3" in d


def test_main_reduced_real(monkeypatch):
    """main to the record on 1 cell x 3 forms x 4 coarse C (quick): d from the written states equals the march's own
    differences; one LU per step system and one per projection = 2 / C; the states file holds every (form, cell, C)."""
    monkeypatch.setenv("A1_WORKERS", "1")
    monkeypatch.setattr(BC, "RATIOS", (10.0,))
    monkeypatch.setattr(BC, "CELLS", (("S", 0.0),))
    monkeypatch.setattr(BC, "CS", (0.5, 0.25, 0.125, 0.0625))
    d = tempfile.mkdtemp()
    try:
        out = os.path.join(d, "c.json")
        assert K.main([out]) == 3                               # Ta / Tc need the full 12 cells: not all True here
        rec = json.load(open(out))
        z = np.load(out + ".npz")
        assert len(z.files) == 12 and len(rec["rows"]) == 12
        assert all(r["lu_count"] == 2.0 / r["C"] for r in rec["rows"])
        rows = [dict(r, x=z["%s|%s|%g" % (r["form"], r["cell"], r["C"])]) for r in rec["rows"]]
        for f in K.FORMS:
            xs = [K.march(f, 10.0, C, 0.0, "S")[0] for C in BC.CS]
            want = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]
            assert K.dseq(rows, f, "10_S_0") == want
        assert K.main([out]) == 2                               # the output exists
    finally:
        shutil.rmtree(d)
