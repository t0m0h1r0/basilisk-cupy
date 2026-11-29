"""#178 (design/178_hydrostatic_heights.md section 10.3, fa78ad4; F, 2026-11-29): the isolation runs T1-T3 with the
outputs of T5. Not a fix. The base: 45 degrees, N = 32, face density mean, delta = 0.0137 (the plane cuts the top wall
0.44 cells from the corner), reduced gravity, density ratio 1000, t = 20 (cases.r0_178_e2.hydro's set-up).

  T1  A-1 without its extrapolation: the contact cells' wall-normal heights are dropped but NOT refilled with
      h = 2 h1 - h2 (the library's next means: the other axis's height, then the PLIC centroid); the closed-wall
      padding kept; B-1 on. Raw, and with the t = 0 potential subtracted (as T3).
  T2  the distance of the top-wall cut from the corner: 0.1, 0.44, 1, 2, 4 cells (delta = d / N), with A-1 + B-1,
      and with the library's form with the t = 0 potential subtracted (T3's form).
  T3  the library's form (mirrored walls, no B-1), its potential minus its own t = 0 value (where both are defined:
      the plane's exact balance's error removed; a diagnostic, not a method).
  T5  max|u| every 0.1; the fraction, the potential and the heights of the 3 x 3 cells at the two corners the plane
      passes (top-left, bottom-right) every 0.1.

  The reading (fixed before the runs, C's minor via F): by the presence of a growth rate, not by the size of max|u|.
  "grows" <=> max|u|(20) > 1.1 max|u|(1) (design/168 R5, no floor) AND the least-squares slope of log max|u| over
  t in [5, 20] is above 0.05 per unit time (D's measured rates: 0.4-2.5). Both numbers recorded.
  Predictions (design 10.3): H-c: T1 does not grow, T3 does not grow, T2 grows at 0.1-1 cells and not at >= 2;
  H-d: T1 grows, T3 grows, T2 the same with and without A-1.

    python -m cases.r0_178_t       # docs/figures/r0_178_t.json
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time

import numpy as np

SAMPLES = tuple(round(0.1 * k, 10) for k in range(1, 201))


def _corners(a, n):
    return {"top_left": np.asarray(a)[0:3, n - 3:n].tolist(), "bottom_right": np.asarray(a)[n - 3:n, 0:3].tolist()}


@contextlib.contextmanager
def potentials(form, record):
    """TwoPhase's reduced gravity potential for ``form``:
      "a1b1"      A-1 + B-1 (cases.r0_178_e2);
      "a1-noext"  A-1 with the contact heights dropped and not extrapolated, B-1 on (T1);
      "library"   the library's ``position`` of f;
      and "+sub" appended: minus the potential's own t = 0 value where both are defined (T3).
    The surface tension is not used here. ``record`` gets the corners' f / phi / heights every 0.1."""
    from basilisk_cupy.interface import two_phase
    from basilisk_cupy.interface.heights import NODATA, heights, position
    from cases import r0_178_e2 as e2

    T = two_phase.TwoPhase
    orig = T.add_reduced_gravity
    base, sub = form.split("+")[0], form.endswith("+sub")

    def add_reduced_gravity(self, G=(0.0, 0.0), Z=(0.0, 0.0)):
        G1 = ((self.rho2 - self.rho1) * G[0], (self.rho2 - self.rho1) * G[1])
        state = {"phi0": None, "next": 0.0}

        def pot(tp):
            xp = tp.f.grid.xp
            f = tp.f.interior
            if base == "library":
                c, hs = f, heights(f, tp.f.bc)
            else:
                c = e2.decision_copy(f, xp)
                hs = e2.heights_closed(c, tp.f.bc)
                if base == "a1b1":
                    hs = e2.contact_and_extrapolate(c, tp.f.bc, hs, xp)
                else:
                    hs = _contact_only(c, tp.f.bc, hs, xp)
            phi = position(c, tp.f.bc, tp.f.grid, G1, Z, hs=hs)
            phi = np.asarray(phi)
            if state["phi0"] is None:
                state["phi0"] = phi.copy()
                record["phi0_corners"] = _corners(phi, phi.shape[1])
                ok = phi < NODATA / 2
                record["phi0_max"] = float(np.abs(phi[ok]).max()) if ok.any() else 0.0
            out = phi
            if sub:
                p0 = state["phi0"]
                both = (phi < NODATA / 2) & (p0 < NODATA / 2)
                out = np.where(both, phi - p0, phi)
            t = float(tp.ns.clock.t)
            if t >= state["next"] - 1e-9:
                n = phi.shape[1]
                record.setdefault("corners", []).append(
                    {"t": t, "f": _corners(f, n), "phi": _corners(phi, n),
                     "hx": _corners(hs[0], n), "hy": _corners(hs[1], n)})
                state["next"] += 0.1
            return xp.asarray(out)

        self.potentials.append(pot)

    T.add_reduced_gravity = add_reduced_gravity
    try:
        yield
    finally:
        T.add_reduced_gravity = orig


def _contact_only(c, bc, hs, xp):
    """A-1 step 2 only: the contact cells' wall-normal heights dropped (cases.r0_178_e2.contact_and_extrapolate
    without its sweeps)."""
    from basilisk_cupy.boundary import LOWER, UPPER
    from basilisk_cupy.interface.heights import NODATA
    from cases.r0_178_e2 import _wall_phase

    hs = [h.copy() for h in hs]
    n = c.shape
    for ax in range(2):
        for side in (LOWER, UPPER):
            if bc.get(ax, side).periodic:
                continue
            i0, i1 = (0, 1) if side == LOWER else (n[ax] - 1, n[ax] - 2)
            take = [slice(None)] * 2
            take[ax] = i0
            row = c[tuple(take)]
            take[ax] = i1
            H = _wall_phase(row, c[tuple(take)], xp)
            m = row.shape[0]
            partial = (row > 0.0) & (row < 1.0)
            Hl = xp.concatenate([H[:1], H[:-1]])
            Hr = xp.concatenate([H[1:], H[-1:]])
            contact = partial & ((Hl != Hr) | (xp.arange(m) == 0) | (xp.arange(m) == m - 1))
            take[ax] = i0
            hs[ax][tuple(take)] = xp.where(contact, NODATA, hs[ax][tuple(take)])
    return hs


def growth(hist):
    t = np.array([x["t"] for x in hist])
    u = np.array([x["cells"] for x in hist])
    u1 = float(u[np.argmin(abs(t - 1.0))])
    u20 = float(u[np.argmin(abs(t - 20.0))])
    sel = (t >= 5.0 - 1e-9) & (u > 0) & np.isfinite(u)
    slope = float(np.polyfit(t[sel], np.log(u[sel]), 1)[0]) if sel.sum() > 2 else None
    grows = bool(u20 > 1.1 * u1 and slope is not None and slope > 0.05)
    return {"u_t1": u1, "u_t20": u20, "ratio": u20 / u1 if u1 > 0 else None, "slope_5_20": slope, "grows": grows}


def run(form, d_cells=0.44, n=32, kind="mean", t_end=20.0):
    import warnings

    warnings.filterwarnings("ignore")
    import importlib

    from cases.r0_178_e2 import plane_fraction
    from cases.r0p2_pressure_momentum import hydrostatic

    fractions = importlib.import_module("basilisk_cupy.interface.fractions")
    off = 0.0137 if abs(d_cells - 0.44) < 1e-12 else d_cells / n       # the base keeps the audit's delta
    orig = fractions.fraction
    fractions.fraction = lambda grid, phi, **k: grid.xp.asarray(plane_fraction(grid, 45.0, off))
    record = {}
    t0 = time.time()
    try:
        with potentials(form, record):
            out = hydrostatic(kind, 45.0, "reduced", n, t_end=t_end, offset=off, samples=SAMPLES)
    finally:
        fractions.fraction = orig
    g = growth(out["history"]) if out["history"] else {}
    return {"form": form, "d_cells": d_cells, "offset": off, "n": n, "kind": kind, "failed": out["failed"],
            "history": out["history"], **g, "phi0_max": record.get("phi0_max"),
            "phi0_corners": record.get("phi0_corners"), "corners": record.get("corners", [])[:: 10],
            "seconds": time.time() - t0}


def jobs():
    J = [dict(form="a1-noext"), dict(form="a1-noext+sub"), dict(form="library+sub"), dict(form="library")]
    for d in (0.1, 0.44, 1.0, 2.0, 4.0):
        J.append(dict(form="a1b1", d_cells=d))
        if d != 0.44:
            J.append(dict(form="library+sub", d_cells=d))
    return J


def _job(kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return run(**kw)
    except Exception as exc:  # noqa: BLE001
        return dict(kw, error=repr(exc)[:300])


def main():
    import multiprocessing as mp

    res = []
    path = os.path.join("docs", "figures", "r0_178_t.json")
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "5"))) as pool:
        for r in pool.imap_unordered(_job, jobs()):
            res.append(r)
            print(r.get("form"), r.get("d_cells"), r.get("error") or "", "u1 %s u20 %s slope %s grows %s phi0 %s"
                  % tuple(("%.2e" % r[k]) if isinstance(r.get(k), float) else r.get(k)
                          for k in ("u_t1", "u_t20", "slope_5_20", "grows", "phi0_max")), flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)


if __name__ == "__main__":
    main()
