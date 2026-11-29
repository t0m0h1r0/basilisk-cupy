"""#178 (design/178_hydrostatic_heights.md, f32fd29; B's approval of 2026-11-29): the fixed form A-1 + B-1, from
hooks on the potentials (the library is unchanged).

  B-1  the decision copy c~ = 0 (f <= 1e-10), 1 (f >= 1 - 1e-10), f otherwise; the heights, the interfacial cells,
       the position (reduced gravity's potential), the curvature and the PLIC normals are made from c~, for BOTH the
       position and the curvature; the face force's (f_r - f_l), the transport and the properties keep f.
  A-1  for the position only: the wall ghost cells of every layer are filled with the wall side's phase H of the
       boundary cell (H = 1 if c0 >= 1, 0 if c0 <= 0, 1 if 0 < c0 < 1 and c1 < c0, 0 if c1 > c0, round(c0) if c1 = c0;
       c0 the cell on the wall, c1 its inner neighbour); in the wall row, the partial cells whose two along-wall
       neighbours' H differ (and the box corners' partial cells) drop their wall-normal height; dropped and missing
       wall-normal heights of the wall row are filled from the two along-wall neighbours, h = 2 h1 - h2 (in sweeps
       from either side, using the filled values). Then the library's rule (|h| <= 1 heights -> the other axis -> the
       PLIC centroid). The curvature keeps the library's mirrored walls (90 degrees).

    python -m cases.r0_178_e2 one        # the first single check (theta = 30, delta = 0.40, N = 64)
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time

import numpy as np

EPS = 1e-10


def decision_copy(f, xp):
    return xp.where(f <= EPS, 0.0, xp.where(f >= 1.0 - EPS, 1.0, f))


# --- A-1: the heights with the walls closed by the wall side's phase --------------------------------------------------
def _wall_phase(c0, c1, xp):
    return xp.where(c0 >= 1.0, 1.0, xp.where(c0 <= 0.0, 0.0, xp.where(c1 < c0, 1.0,
                    xp.where(c1 > c0, 0.0, xp.round(c0)))))


def pad_closed(c, bc, width):
    """``c`` with ``width`` ghost layers: periodic axes wrapped, wall sides filled with the wall side's phase H of each
    line of cells normal to the wall (every layer the same H)."""
    from basilisk_cupy.boundary import LOWER, UPPER

    xp = np if isinstance(c, np.ndarray) else __import__("cupy")
    out = c
    for ax in range(c.ndim):
        parts = []
        for side in (LOWER, UPPER):
            cond = bc.get(ax, side)
            idx = [slice(None)] * c.ndim
            if cond.periodic:
                idx[ax] = slice(-width, None) if side == LOWER else slice(0, width)
                parts.append(out[tuple(idx)])
                continue
            i0, i1 = (0, 1) if side == LOWER else (-1, -2)
            idx[ax] = i0
            c0 = out[tuple(idx)]
            idx[ax] = i1
            c1 = out[tuple(idx)]
            H = xp.expand_dims(_wall_phase(c0, c1, xp), ax)
            reps = [1] * c.ndim
            reps[ax] = width
            parts.append(xp.tile(H, reps))
        out = xp.concatenate([parts[0], out, parts[1]], axis=ax)
    return out


def heights_closed(c, bc):
    """The library's heights (``heights.heights``), with the closed-wall padding (width 4 once; the shifted columns
    are windows of it, as the library's padding of the shifted array would give for a consistent extension)."""
    from basilisk_cupy.interface.heights import _column_propagation, _half_column, _sl

    xp = np if isinstance(c, np.ndarray) else __import__("cupy")
    n = c.shape
    G = 2
    c4 = pad_closed(c, bc, 4)
    cpad = c4[2:-2, 2:-2]
    hs = []
    for axis in range(2):
        h = None
        for j in (-1, 1):
            idx = [slice(2, 2 + n[0] + 2 * G), slice(2, 2 + n[1] + 2 * G)]
            idx[axis] = slice(2 + 2 * j, 2 + 2 * j + n[axis] + 2 * G)
            spad = c4[tuple(idx)]                       # the column shifted by 2 j, padded by 2
            h = _half_column(xp, cpad, spad, h, axis, j, n)
        hs.append(h)
    return _column_propagation(xp, hs)


def contact_and_extrapolate(c, bc, hs, xp):
    """A-1 steps 2-3 on the wall rows: drop the wall-normal height of the contact cells, then fill the missing
    wall-normal heights of the wall row from the two along-wall neighbours (h = 2 h1 - h2), sweeping both ways."""
    from basilisk_cupy.boundary import LOWER, UPPER
    from basilisk_cupy.interface.heights import NODATA, height

    hs = [h.copy() for h in hs]
    n = c.shape
    for ax in range(2):                                  # ax: the wall-normal axis
        for side in (LOWER, UPPER):
            if bc.get(ax, side).periodic:
                continue
            i0, i1 = (0, 1) if side == LOWER else (n[ax] - 1, n[ax] - 2)
            take = [slice(None)] * 2
            take[ax] = i0
            row = c[tuple(take)]
            take[ax] = i1
            inner = c[tuple(take)]
            H = _wall_phase(row, inner, xp)
            m = row.shape[0]
            partial = (row > 0.0) & (row < 1.0)
            Hl = xp.concatenate([H[:1], H[:-1]])
            Hr = xp.concatenate([H[1:], H[-1:]])
            contact = partial & ((Hl != Hr) | (xp.arange(m) == 0) | (xp.arange(m) == m - 1))
            take[ax] = i0
            hrow = hs[ax][tuple(take)].copy()
            hrow = xp.where(contact, NODATA, hrow)
            for order in (range(m), range(m - 1, -1, -1)):
                step = 1 if order.step == 1 else -1
                for i in order:
                    if not bool(partial[i]) or hrow[i] < NODATA / 2:
                        continue
                    a, b = i - step, i - 2 * step         # the two neighbours already passed on this sweep
                    if 0 <= a < m and 0 <= b < m and hrow[a] < NODATA / 2 and hrow[b] < NODATA / 2:
                        hrow[i] = 2.0 * float(height(hrow[a], xp)) - float(height(hrow[b], xp))
            hs[ax][tuple(take)] = hrow
    return hs


def position_closed(c, bc, grid, G, Z):
    """``heights.position`` with the A-1 heights."""
    from basilisk_cupy.interface.heights import position

    xp = np if isinstance(c, np.ndarray) else __import__("cupy")
    hs = contact_and_extrapolate(c, bc, heights_closed(c, bc), xp)
    return position(c, bc, grid, G, Z, hs=hs)


@contextlib.contextmanager
def fixed_form(a1=True, b1=True, record=None):
    """TwoPhase's reduced gravity and surface tension potentials replaced by the A-1 / B-1 forms."""
    from basilisk_cupy.interface import two_phase
    from basilisk_cupy.interface.curvature import curvature
    from basilisk_cupy.interface.heights import position

    T = two_phase.TwoPhase
    orig_g, orig_s = T.add_reduced_gravity, T.add_surface_tension

    def add_reduced_gravity(self, G=(0.0, 0.0), Z=(0.0, 0.0)):
        G1 = ((self.rho2 - self.rho1) * G[0], (self.rho2 - self.rho1) * G[1])

        def pot(tp):
            xp = tp.f.grid.xp
            c = decision_copy(tp.f.interior, xp) if b1 else tp.f.interior
            if a1:
                return position_closed(c, tp.f.bc, tp.f.grid, G1, Z)
            return position(c, tp.f.bc, tp.f.grid, G1, Z)

        self.potentials.append(pot)

    def add_surface_tension(self, sigma, curvature_method="basilisk"):
        orig_s(self, sigma, curvature_method)
        if b1 and curvature_method == "basilisk":
            self.potentials[-1] = lambda tp: curvature(decision_copy(tp.f.interior, tp.f.grid.xp), tp.f.bc,
                                                       tp.f.grid, tp.sigma)

    T.add_reduced_gravity, T.add_surface_tension = add_reduced_gravity, add_surface_tension
    try:
        yield
    finally:
        T.add_reduced_gravity, T.add_surface_tension = orig_g, orig_s


# --- exact plane volume fractions (#178: the library's fraction() errs on degenerate inputs) ---------------------------
def plane_fraction(grid, th_deg, off):
    """Exact cell fractions of the heavy side n . (x - x0) < 0, n = (sin th, cos th), x0 = (0.5, 0.5 + off)."""
    from basilisk_cupy.interface.geometry import line_area

    th = math.radians(th_deg)
    nx, ny = math.sin(th), math.cos(th)
    n = grid.n
    h = float(grid.h[0])
    xc = (np.arange(n[0]) + 0.5) * h
    yc = (np.arange(n[1]) + 0.5) * h
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    alpha = (nx * (0.5 - X) + ny * (0.5 + off - Y)) / h
    return np.asarray(line_area(nx + 0.0 * alpha, ny + 0.0 * alpha, alpha))


def hydro(th, off, n=32, t_end=1.0, a1=True, b1=True, samples=(0.01, 0.1, 0.5, 1.0), kind="smooth",
          gravity="reduced"):
    """cases.r0p2_pressure_momentum.hydrostatic (reduced gravity, density ratio 1000, slip box, DT = 0.5 / N) with the
    exact plane fractions and the A-1 / B-1 potentials."""
    import warnings

    warnings.filterwarnings("ignore")
    import importlib

    from cases.r0p2_pressure_momentum import hydrostatic

    fractions = importlib.import_module("basilisk_cupy.interface.fractions")

    orig = fractions.fraction

    def exact(grid, phi, **k):
        return grid.xp.asarray(plane_fraction(grid, th, off))

    fractions.fraction = exact
    t0 = time.time()
    try:
        with fixed_form(a1=a1, b1=b1):
            out = hydrostatic(kind, th, gravity, n, t_end=t_end, offset=off, samples=samples)
    finally:
        fractions.fraction = orig
    out.update({"a1": a1, "b1": b1, "seconds": time.time() - t0})
    return out


AUDIT = ((37.5, 0.45, 64), (30.0, 0.40, 64), (26.565, 0.40, 64), (5.0, -0.45, 32), (37.5, 0.0, 64),
         (40.0, 0.0137, 64))                       # the audit's failing set-ups (wall type, sliver type)


def e2_jobs():
    J = [dict(th=th, off=off, n=n, kind="smooth", gravity="reduced") for th, off, n in AUDIT]
    J += [dict(th=th, off=0.0137, n=n, kind=k, gravity=g) for k in ("smooth", "mean", "gfm")
          for g in ("plain", "reduced") for th in (0.0, 10.0, 26.565, 45.0) for n in (32, 64, 128)]
    return sorted(J, key=lambda a: -a["n"])


def _e2_job(kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    r = hydro(t_end=20.0, samples=(0.01, 1.0, 10.0, 20.0), **kw)
    h = {round(x["t"], 6): x["cells"] for x in r["history"]}
    return dict(kw, u_t1=h.get(1.0), u_t20=h.get(20.0), failed=r["failed"], history=r["history"],
                seconds=r["seconds"])


def e2_main(path=os.path.join("docs", "figures", "r0_178_e2.json")):
    import multiprocessing as mp

    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "8"))) as pool:
        for r in pool.imap_unordered(_e2_job, e2_jobs()):
            res.append(r)
            print(r["th"], r["off"], r["n"], r["kind"], r["gravity"], r["u_t1"], r["u_t20"], r["failed"], flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1, default=float)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "one"
    if which == "E2":
        return e2_main()
    if which == "one":
        for a1, b1 in ((False, False), (True, True)):
            r = hydro(30.0, 0.40, n=64, a1=a1, b1=b1)
            print("A-1" if a1 else "lib", [(x["t"], "%.2e" % x["cells"]) for x in r["history"]], r["failed"],
                  round(r["seconds"]))


if __name__ == "__main__":
    main()
