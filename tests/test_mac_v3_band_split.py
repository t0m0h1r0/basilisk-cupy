"""prototypes/mac_v3/band_split (#631 diagnosis, E 7689460570 / 7689466641 / 7690934693): the copied assembly gives
band_a1.step_ploc_w's step, one sweep solves 2 q small systems, the GMRES product count's known answer and its best
iterate, the 96.1 solve agrees with the direct one, and the peak-RSS reset reads a known allocation."""

import math

import numpy as np

from prototypes.mac_v3 import band_a1 as A
from prototypes.mac_v3 import band_split as S


def test_assembly_is_step_ploc_w_and_sweep_counts():
    B, k, ths, u0, K, R, parts = S.case_system(16, 0.25)
    xd = A.solve_balanced(K, R)
    a, b = parts["pos"][parts["U_last"]]
    assert np.array_equal(B.project(parts["ms"][-1], xd[a:b]), A.step_ploc_w(B, k, u0, ths)[0])
    sp = S.Split(parts)
    n0 = sp.n_small
    sp.sweep(np.zeros(parts["nz"]), np.zeros(parts["no"]), u0)
    assert sp.n_small - n0 == 2 * parts["q"] and parts["q"] == 14
    # the sweep from the direct solve's (c, p) rebuilds the band blocks: the floor is near the direct residual
    assert S.floor_res(K, R, parts, u0, xd) < 10 * A.solve_balanced.last_res


def test_split_solve_matches_direct():
    B, k, ths, u0, K, R, parts = S.case_system(16, 0.25)
    xd = A.solve_balanced(K, R)
    x, info = S.solve_split(K, R, parts, u0)
    assert info["reached"] and info["scaled_res"] <= 1e-10
    assert np.linalg.norm(x - xd) / np.linalg.norm(xd) <= 1e-8
    assert info["small_total"] >= info["small_in_products"] == 2 * parts["q"] * info["n_it"]


def test_gmres_count_and_best_iterate():
    dg = 1.0 + 1e-14 * np.arange(10)
    x, n, ok, r = S.gmres(lambda v: dg * v, lambda v: v, np.ones(10),
                          lambda v: np.linalg.norm(dg * v - 1.0) / math.sqrt(10), 1e-10)
    assert n == 1 and ok
    # an unreachable line: the best iterate is returned, not the last one
    d = np.linspace(1.0, 5.0, 6)
    x, n, ok, best = S.gmres(lambda v: d * v, lambda v: v, np.ones(6), lambda v: np.linalg.norm(d * v - 1.0) + 1e-3, 0.0, 6)
    assert not ok and abs(best - 1e-3) < 1e-9


def test_peak_rss_reset_reads_an_allocation():
    got = S.in_process(S._rss_probe, 200)
    assert abs(got - 200.0) <= 20.0
