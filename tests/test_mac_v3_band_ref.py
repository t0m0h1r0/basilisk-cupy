"""prototypes/mac_v3/band_ref (#482 B 7692721039 3): the common reference's limits (used only above 10 d_ref and 3 d_ref),
the error table, and read() with the reference: one limit for every form, so R-a is 0; the default read is unchanged."""

import numpy as np

from prototypes.mac_v3 import band_cost_read as R
from prototypes.mac_v3 import band_ref as F

CELL = "10_S_0"


def _states(coef, power=2.0):
    st, rows = {}, {}
    for f in R.FORMS:
        for C in R.CS:
            st[(f, CELL, C)] = np.array([1.0 + coef[f] * C ** power, 0.0])
            rows[(f, CELL, C)] = {"form": f, "cell": CELL, "C": C, "G": 2.0 / C,
                                  "L": {"A1": 4.0, "Q8": 16.0, "P": 0.0}[f] / C, "lu_unknowns": {"A1": 1.0, "Q8": 3.0, "P": 2.0}[f] / C,
                                  "k_nnz": 1, "lu_nnz": 1, "wall_s": 1.0, "max_rss_mb": 1.0}
    return {"rows": list(rows.values())}, st, rows


def test_limits_r1_used_rule():
    rec, st, rows = _states({"A1": 1.0, "Q8": 8.0, "P": 16.0})
    ref = {CELL: (np.array([1.0, 0.0]), 1e-4)}
    lim = F.limits_r1(ref)(st, CELL)
    e = lim["A1"]["e"]
    assert abs(e[0.25] - 0.0625) < 1e-15
    # A1 at 1/32: e = 9.8e-4 >= 10 d_ref = 1e-3? no -> not used; at 1/16: 3.9e-3 -> used
    assert not lim["A1"]["used"][0.03125] and lim["A1"]["used"][0.0625]
    assert all(lim[f]["xhat"] is ref[CELL][0] for f in R.FORMS)


def test_read_with_the_common_reference():
    rec, st, rows = _states({"A1": 1.0, "Q8": 8.0, "P": 16.0})
    ref = {CELL: (np.array([1.0, 0.0]), 1e-7)}
    table, summ = R.read(rec, st, rows, limits_fn=F.limits_r1(ref), name=F.NAME)
    assert summ["name"] == F.NAME and all(r["R-a"] == 0.0 for r in table)
    assert all(r["word"]["Q8"] == "優位" for r in table)
    # the default read (each form's own limit) is unchanged
    t2, s2 = R.read(rec, st, rows)
    assert s2["name"].startswith("各方式の自己の極限")


def test_error_table_ratios_and_unread():
    rec, st, rows = _states({"A1": 1.0, "Q8": 8.0, "P": 16.0})
    ref = {CELL: (np.array([1.0, 0.0]), 1e-3)}
    t = F.error_table(st, ref)["A1|" + CELL]
    assert np.allclose(t["ratio"], [4.0, 4.0, 4.0])
    assert t["read"] == [True, True, True, False]                 # 1/32: e = 9.8e-4 < 3 d_ref = 3e-3
