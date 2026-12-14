"""prototypes/mac_v3/band_cost_read (E's lines #482 7687969699 / 7688071090): known answers on artificial end states."""

import math

import numpy as np

from prototypes.mac_v3 import band_cost_read as R

CELL = "10_S_0"


def _fake(xstar, coef, power=2.0, cost=None):
    """states x_C = xstar[f] + coef[f] C^power; rows with G = 2 / C, L, and lu_unknowns = cost[f] / C."""
    cost = cost or {"A1": 1.0, "Q8": 3.0, "P": 2.0}
    states, rows = {}, {}
    for f in R.FORMS:
        for C in R.CS:
            states[(f, CELL, C)] = xstar[f] + coef[f] * C ** power
            rows[(f, CELL, C)] = {"form": f, "cell": CELL, "C": C, "G": 2.0 / C, "L": {"A1": 4.0, "Q8": 16.0, "P": 0.0}[f] / C,
                                  "lu_unknowns": cost[f] / C, "k_nnz": 1, "lu_nnz": 1, "wall_s": 1.0, "max_rss_mb": 1.0}
    rec = {"rows": list(rows.values())}
    return rec, states, rows


def _vec(v):
    return np.array([v, 0.0])


def test_same_limit_a1_more_accurate_and_cheaper_is_superior():
    xs = {f: _vec(1.0) for f in R.FORMS}
    # P's error 16 x A1's (A1 reaches e* 2 C coarser); Q8 8 x A1's, so Q8 never reaches at the coarsest C (both at
    # C = 1/4 would leave the interval open: "決まらない", the ladder's quantisation)
    co = {"A1": _vec(1.0), "Q8": _vec(8.0), "P": _vec(16.0)}
    rec, st, rows = _fake(xs, co)
    table, summ = R.read(rec, st, rows)
    assert len(table) == 3 and all(r["word"]["Q8"] == "優位" and r["word"]["P"] == "優位" for r in table)
    assert summ["Q8"] == "優位" and summ["P"] == "優位"
    r = table[-1]                                                 # e* = e_P(1/32): A1 reaches at 1/8
    assert r["bracket"]["A1"][3] == 0.125 and r["bracket"]["P"][3] == 0.03125
    assert r["G_A1_over_G_P"] == 0.5                                   # G_A1(1/8) / G_P(1/16): the interval's worst side
    # at e* = e_P(1/8) A1 reaches at the coarsest C and P at 1/8: the worst side G_A1(1/4) / G_P(1/4) = 1 > 1/2
    assert table[0]["G_A1_over_G_P"] == 1.0 and not summ["P_全体の解きを減らす"]


def test_different_limits_are_unreadable():
    xs = {"A1": _vec(1.0), "Q8": _vec(1.0), "P": _vec(1.5)}
    co = {f: _vec(1.0) for f in R.FORMS}
    rec, st, rows = _fake(xs, co)
    table, summ = R.read(rec, st, rows)
    assert all(r["word"]["P"] == "読めない（共通の極限が無い）" for r in table) and summ["P"] == "混在"


def test_first_order_sequence_fails_the_reference_or_order():
    xs = {f: _vec(1.0) for f in R.FORMS}
    co = {f: _vec(1.0) for f in R.FORMS}
    rec, st, rows = _fake(xs, co, power=1.0)                      # p = 2 Richardson on a first-order sequence
    table, summ = R.read(rec, st, rows)
    assert all(r["word"]["Q8"].startswith("読めない") for r in table)


def test_bracket_and_ratio_word_edges():
    lim = {"e": {0.25: 1.0, 0.125: 0.25, 0.0625: 0.0625, 0.03125: 0.015625}, "used": {C: True for C in R.CS}}
    assert R.bracket(lim, 0.25, lambda C: 1 / C) == ("届く", 4.0, 8.0, 0.125)
    assert R.bracket(lim, 2.0, lambda C: 1 / C)[0] == "梯子の外"
    assert R.bracket(lim, 1e-3, lambda C: 1 / C)[0] == "届かない"
    w, iv = R.ratio_word(("届く", 4.0, 8.0, 0.125), ("届く", 16.0, 32.0, 0.03125))
    assert w == "優位" and iv == (4.0 / 32.0, 8.0 / 16.0)
    assert R.ratio_word(("届く", 4.0, 8.0, 0.1), ("届く", 6.0, 12.0, 0.1))[0] == "決まらない"
    assert R.ratio_word(("届かない", None, None, None), ("届く", 1.0, 2.0, 0.1))[0] == "届かない"
    assert math.isinf(R.ratio_word(("届く", 1.0, 2.0, 0.1), ("梯子の外", None, 3.0, 0.25))[1][1])


def test_model_word_and_g_ratio_over_the_intervals():
    """E #630 7688983787 Minor 1: the model words and G_A1 / G_P read the ladder's intervals, not the reaching C only."""
    xs = {f: _vec(1.0) for f in R.FORMS}
    rec, st, rows = _fake(xs, {f: _vec(1.0) for f in R.FORMS})
    # same C for both: A1's G interval [G(C_prev), G(C)] = the opponent's -> not superior (upper 2/C > lower 2/C_prev)
    w, _ = R.model_word(rows, CELL, 0.0625, 0.0625, "A1", "Q8")
    assert w == "比べられない"
    # A1 two C coarser: A1 upper G(1/8) = 16 <= Q8 lower G(1/16) = 32, L: 4/(1/8) = 32 <= 16/(1/16) = 256
    assert R.model_word(rows, CELL, 0.125, 0.03125, "A1", "Q8")[0] == "優位"
    # A1 at 1/32 (G [32, 64], L [64, 128]) against Q8 at the coarsest C (G [0, 8], L [0, 64]): inferior in both
    assert R.model_word(rows, CELL, 0.03125, 0.25, "A1", "Q8")[0] == "劣位"
    assert R.g_ratio_upper(rows, CELL, 0.125, 0.03125) == 16.0 / 32.0
    assert R.g_ratio_upper(rows, CELL, 0.125, 0.25) is None               # P reaches at the coarsest C
