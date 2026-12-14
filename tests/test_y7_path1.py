"""#145 F 7367523959: Y7 on path (i) (prototypes/mac_v3/y7_path1.py) -- the same layout and masses as path (ii)
(Grid3), and with the default transport (KA1: P1c, K-A, Transport3) the same energy ratios as stage1.y7_run (path (ii))
to roundoff over a few steps (the tool row before MA is read); the contexts give the scheme asked for."""

import functools

import numpy as np
import pytest

from prototypes.mac_v3.ka import default_ka
from prototypes.mac_v3.p1b import default_form


def test_same_face_masses():
    from prototypes.mac_v2.tp import TwoPhaseGrid
    from prototypes.mac_v3.grid3 import Grid3
    f = np.random.default_rng(0).random((8, 8))
    a = TwoPhaseGrid(8, "periodic", rho=(1.0, 1e-3), mu=(0.0, 0.0)).face_mass(f)
    b = Grid3(8, True, True, rho=(1.0, 1e-3)).face_mass(f)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("ratio,ic", [(1e3, "L"), (1e4, "L"), (1e3, "S")])
def test_ka1_matches_path_ii(ratio, ic):
    from prototypes.mac_v3.stage1 import y7_run
    from prototypes.mac_v3.y7_path1 import y7_path1_run
    with default_ka(), default_form("P1c"):
        a = y7_path1_run(ratio=ratio, ic=ic, steps=4)
        b = y7_run(ratio=ratio, ic=ic, steps=4)
    assert a["status"] == b["status"] == "DONE" and a["steps"] == 4 and a["dt"] == b["dt"]
    assert max(abs(x - y) / abs(y) for x, y in zip(a["r"], b["r"])) < 1e-10


def test_scheme_of_each_form():
    from prototypes.mac_v3 import e4i_boundary as B
    from prototypes.mac_v3 import s1v3, y7_path1 as Y
    init = s1v3.S1V3.__init__
    saved = Y.y7_path1_run
    Y.y7_path1_run = functools.partial(saved, steps=4)
    try:
        got = {}
        for form in ("iMA", "iKA1", "iKA"):
            r = B.run_one(form, 1e3, "L")
            sc, st = r["dossier"]["scheme"], r["dossier"]["settings"]
            got[form] = (r["status"], sc["integrator"], sc["form"], sc["carry"], sc["transport"], st["m_w"], st["path"])
    finally:
        Y.y7_path1_run = saved
    assert got == {"iMA": ("DONE", "S1V3", "P1c", "KA", "TransportMA", 16, "i"),
                   "iKA1": ("DONE", "S1V3", "P1c", "KA", "Transport3", None, "i"),
                   "iKA": ("DONE", "S1V3", "plain", "KA", "Transport3", None, "i")}
    assert s1v3.S1V3.__init__ is init                                # the contexts restored
