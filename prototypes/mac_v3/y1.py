"""#319 V-3 stage 1, Y1 (design/319 17.4, 17.5, 17.6a (2)): one density-weighted projection of the two-phase layer
(periodic), against the exact solution of design/checks/319_v3_oblique_layer_reference.py (m = 1).

Placements of stage 1: parallel n = (0, 1) with the interface on a face / at a cell centre / 0.3 h off a face, and
oblique n = (1, 2) 0.3 h off a line through grid nodes; N = 32, 64; density ratio 1e3. The layer: heavy where
alpha <= n . x < beta (mod 1), beta = alpha + 1/2. alpha = 1/4 + c h |n| with c = 0 (face; for n = (1, 2) the line
n . x = 1/4 passes through nodes), 1/2 (cell centre; parallel only) or 0.3.

One run: the input w (the exact face averages of the reference's w), the cell fractions (exact, below), Grid3's
projection (dual masses = the arithmetic mean of the cells; tolerance 1e-10). Recorded: the divergence after the
projection (design/168 1: h max|div| / U_ref, U_ref = the input's max speed), the errors3 split against the exact face averages and against
the mass-weighted averages (the reference's ``dual``), per region and component.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOL = 1e-10
PLACEMENTS = [("parallel_face", (0, 1), 0.0), ("parallel_centre", (0, 1), 0.5), ("parallel_0.3h", (0, 1), 0.3),
              ("oblique12_0.3h", (1, 2), 0.3)]
GRIDS = (32, 64)
RATIO = 1e3


def reference():
    p = os.path.join(ROOT, "design", "checks", "319_v3_oblique_layer_reference.py")
    spec = importlib.util.spec_from_file_location("oblique_ref", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def alpha_of(nvec, c, n):
    return 0.25 + c * math.hypot(*nvec) / n


# --- exact cell fractions of the layer alpha <= a x + b y < beta (mod 1) -----------------------------------------------
def _c1(z, alpha, w):
    """int_0^z chi, chi = 1 on [alpha, alpha + w) mod 1 (alpha in [0, 1), alpha + w <= 1 + alpha)."""
    k = np.floor(z)
    s = z - k
    return k * w + np.clip(s - alpha, 0.0, w)


def _c2(z, alpha, w):
    """int_0^z c1 for z >= 0."""
    k = np.floor(z)
    s = z - k
    i1 = w * w / 2 + w * (1.0 - alpha - w)                 # int_0^1 clip(s - alpha, 0, w) ds
    q = np.where(s < alpha, 0.0, np.where(s < alpha + w, 0.5 * (s - alpha) ** 2, 0.5 * w * w + w * (s - alpha - w)))
    return w * k * (k - 1) / 2 + k * i1 + k * w * s + q


def layer_fraction(n, nvec, alpha, w=0.5):
    """The exact heavy fraction of each cell (i, j) of [i h, (i + 1) h] x [j h, (j + 1) h]."""
    a, b = nvec
    h = 1.0 / n
    al = alpha % 1.0
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    z0 = a * I * h + b * J * h + 8.0                       # shifted positive (second differences are unchanged)
    if a != 0 and b != 0:
        C = lambda z: _c2(z, al, w)  # noqa: E731
        return (C(z0 + a * h + b * h) - C(z0 + a * h) - C(z0 + b * h) + C(z0)) / (a * b * h * h)
    c = a if a != 0 else b
    return (_c1(z0 + c * h, al, w) - _c1(z0, al, w)) / (c * h)


def run_one(name, nvec, c, n, ratio=RATIO, ref=None):
    from prototypes.mac_v3.errors3 import Band, split
    from prototypes.mac_v3.grid3 import Grid3

    ref = ref or reference()
    t0 = time.time()
    alpha = alpha_of(nvec, c, n)
    ex = ref.ObliqueLayer(n=nvec, alpha=alpha, beta=alpha + 0.5, ratio=ratio, m=1)
    wu, wv = ex.faces(n, "w")
    ue, ve = ex.faces(n, "u")
    um, vm, _, _ = ref.dual(ex, n, "u")
    f = layer_fraction(n, nvec, alpha)
    g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio))
    status = "DONE"
    uref0 = float(max(np.abs(wu).max(), np.abs(wv).max()))
    import warnings
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try:
            u, v, _ = g.project(wu, wv, f, TOL * uref0 / g.h)   # the steps' criterion tol x U_ref / h (PR #439)
        except RuntimeError as exc:
            status, u, v = "UNCONVERGED: " + repr(exc)[:120], wu, wv
    unconv = sum(1 for w in ws if "not reached" in str(w.message))
    if unconv and status == "DONE":
        status = "UNCONVERGED"                                   # C's important 1
    uref = float(max(np.abs(wu).max(), np.abs(wv).max()))        # design/168 1: the input's max speed
    div = g.h * float(np.abs(g.div(u, v)).max()) / uref          # h |div|_inf / U_ref after the projection
    iface = Band(nvec, alpha, 0.5)
    rec = {"row": "Y1", "name": name, "n_vec": list(nvec), "c": c, "alpha": alpha, "n": n, "ratio": ratio, "tol": TOL,
           "status": status, "unconverged": unconv, "div_after": div, "uref": uref,
           "div_before": g.h * float(np.abs(g.div(wu, wv)).max()) / uref,
           "fraction_sum_error": float(abs(f.sum() / n ** 2 - 0.5)),
           "split_face_average": split(n, u, v, ue, ve, iface, True, True, GRIDS[0]),
           "split_mass_weighted": split(n, u, v, um, vm, iface, True, True, GRIDS[0]),
           "seconds": time.time() - t0}
    return rec


def control(recs):
    """17.6a (2) Y1's control: the parallel placements reproduce M.5's table -- the face position second order
    (e_n max ratio N 32 -> 64 in [3.3, 4.7], the 2nd-order line of 10.6), the cut positions (centre, 0.3 h): the
    e_n max ratio in [1.6, 2.0]. e_n: the mapped normal error over all cells against the face averages."""
    def en(name, n):
        r = recs["%s|%d" % (name, n)]
        s = r["split_face_average"]["mapped"]
        return max(s[k]["e_n"]["max"] for k in ("band_phys", "interior_heavy", "interior_light"))
    out = {}
    ok = True
    for name, lo, hi in (("parallel_face", 3.3, 4.7), ("parallel_centre", 1.6, 2.0), ("parallel_0.3h", 1.6, 2.0)):
        a, b = en(name, 32), en(name, 64)
        ratio = a / b if b > 0 else float("inf")
        good = lo <= ratio <= hi
        ok = ok and good
        out[name] = {"e_n_max": [a, b], "ratio": ratio, "line": [lo, hi], "ok": bool(good)}
    out["pass"] = bool(ok)
    return out


def main(out_path):
    ref = reference()
    recs = {}
    for name, nvec, c in PLACEMENTS:
        for n in GRIDS:
            r = run_one(name, nvec, c, n, ref=ref)
            recs["%s|%d" % (name, n)] = r
            print("run=Y1 %s n=%d status=%s div=%.2e %.1fs" % (name, n, r["status"], r["div_after"], r["seconds"]),
                  flush=True)
    res = {"runs": recs, "star_div": {k: r["div_after"] <= 1e-8 and r["status"] == "DONE" for k, r in recs.items()}}
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
