"""#178 (design/178_hydrostatic_heights.md section 11.2, 2nd edition 0539948; fixed before the measurement): the
isolation runs with small perturbations (T1'-T3', the linearisation-preserving controls, the interface perturbation,
T2', the grid, the place, the long run): 33 runs. Not a fix.

Base: 45 degrees, N = 32, face density mean, reduced gravity, density ratio 1000, t = 20, exact plane fractions
(cases.r0_178_e2.plane_fraction), the base offset 0.0137 (0.44 cells from the corner; other distances d / N).
Forms (the potentials of cases.r0_178_t.potentials):
  P0  the library's form minus its t = 0 potential ("library+sub");   P1  A-1 without the extrapolation + B-1, minus
  the t = 0 potential ("a1-noext+sub");   P2  A-1 + B-1 ("a1b1");
  P0F / P1F  the forms of P0 / P1 WITHOUT subtracting phi_0, but with the t = 0 face force B(f_0) phi_0 (the face
  acceleration the interfacial force adds at the first call) subtracted at every step (the linearisation kept).
Perturbations: R: eps * r (r uniform in [-1, 1], seed 0, the same arrays for every run) added to both cell velocity
components at t = 0; I: delta f = eps_f r on the cells with 1e-6 <= f_0 <= 1 - 1e-6 only, its mean removed;
L-corner / L-centre: eps times a Gaussian (width 2 cells) centred at the top-left corner's interface cell / at the
interface cell nearest the box centre, on both components.
Records (every run): max|u| of every step; eps_1 = max|u| after the first step, its place (inside the 3 x 3 corner
cells or not) and the ratio of the corner max to the interior max; every 0.1: the number of cells where the potential
is defined and the in / out counts against t = 0's set; the corners' f / phi / heights (cases.r0_178_t); every
multigrid solve's convergence (cases.r0t_v0_record); every 0.1: where the velocity is (``where_growth``: the shares of
sum |u|^2 in the corner boxes, near the wall points, in the interface band, elsewhere; the place of max |u|).
Readings (fixed): the envelope m_k = max|u| over (k - 1, k], k = 1..20; sigma = the least-squares slope of log m_k
over the k with 10 eps_1 < m_k < 1e-6 (at least 4 of them, else k = 5..20); "grows": sigma > 0.05 and m_20 > 3 m_5;
"does not grow": sigma <= 0.05 and m_20 <= 3 m_5; otherwise "undecided". The linear test and the table: design 11.2.

    python -m cases.r0_178_p        # docs/figures/r0_178_p.json
    python -m cases.r0_178_p 13.6   # design/178 13.6: offset 0.0137 as a length, N = 64 / 128 (r0_178_p_13_6.json)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import contextlib
import json
import math
import time

import numpy as np

FORCE0 = {"a": None, "first": None}   # P0F / P1F with form I: B(f_0) phi_0 of the unperturbed plane (design 11.2)
FORMS = {"P0": "library+sub", "P1": "a1-noext+sub", "P2": "a1b1", "P0F": "library", "P1F": "a1-noext"}


@contextlib.contextmanager
def face_force_subtracted(enabled):
    """P0F / P1F: the t = 0 face force (the interfacial force's face acceleration at its first call) subtracted at
    every call."""
    from basilisk_cupy.interface import two_phase, vof_jump

    saved = []
    for cls in (two_phase.TwoPhase, vof_jump.TwoPhaseVOFJump):
        if "_interfacial_force" in cls.__dict__:
            orig = cls.__dict__["_interfacial_force"]

            def wrapped(self, ns, _o=orig):
                before = [ns.a[ax].copy() if hasattr(ns.a[ax], "copy") else ns.a[ax] for ax in range(2)]
                _o(self, ns)
                if not enabled:
                    return
                delta = [ns.a[ax] - before[ax] for ax in range(2)]
                if getattr(self, "_force0", None) is None:
                    # the face force of the UNPERTURBED plane f_0: the first call's (forms R, L: f = f_0 then), or
                    # FORCE0 made beforehand from the unperturbed plane (form I: the first call sees f_0 + delta f)
                    self._force0 = FORCE0["a"] if FORCE0["a"] is not None else [d.copy() for d in delta]
                    FORCE0["first"] = [d.copy() for d in delta]
                for ax in range(2):
                    ns.a[ax] = ns.a[ax] - self._force0[ax]

            saved.append((cls, orig))
            cls._interfacial_force = wrapped
    try:
        yield
    finally:
        for cls, orig in saved:
            cls._interfacial_force = orig


REGIONS = ("corner", "wall_point", "interface", "other")


def where_growth(sp, f, wall_cells, corner=2.0, near=2.0, band_cells=2):
    """Where the velocity is (design/178 14.3 "成長の場所"): the shares of sum |u|^2 in, by precedence, (a) "corner":
    the box's four corner squares of side ``corner`` cells (1/16 of the box: N / 16); (b) "wall_point": within the
    radius ``near`` cells (1/16 of the box) of a point where the interface meets a wall, outside (a); (c)
    "interface": within ``band_cells`` cells (max norm) of a mixed cell (0 < f < 1), outside (a), (b); (d) "other".
    And the place of max |u|, its region, its distance (cells) to the nearest wall point."""
    n0, n1 = sp.shape
    I, J = np.meshgrid(np.arange(n0), np.arange(n1), indexing="ij")
    reg = np.full(sp.shape, 3, dtype=int)
    mixed = (f > 0) & (f < 1)
    band = np.zeros_like(mixed)
    for i, j in np.argwhere(mixed):
        band[max(i - band_cells, 0):i + band_cells + 1, max(j - band_cells, 0):j + band_cells + 1] = True
    reg[band] = 2
    dw = np.full(sp.shape, np.inf)
    for x, y in wall_cells:
        dw = np.minimum(dw, np.hypot(I - x, J - y))
    reg[dw <= near] = 1
    cx = (I + 0.5 <= corner) | (I + 0.5 >= n0 - corner)       # cell centres inside a corner square
    cy = (J + 0.5 <= corner) | (J + 0.5 >= n1 - corner)
    reg[cx & cy] = 0
    e = sp ** 2
    tot = float(e.sum())
    loc = np.unravel_index(int(np.argmax(sp)), sp.shape)
    return {"share": {name: (float(e[reg == k].sum()) / tot if tot > 0 else None) for k, name in enumerate(REGIONS)},
            "max": float(sp.max()), "max_at": [int(loc[0]), int(loc[1])], "max_region": REGIONS[int(reg[loc])],
            "max_to_wall_point": float(dw[loc]) if np.isfinite(dw[loc]) else None}


def _gauss(n, c, width=2.0):
    i = np.arange(n)
    X, Y = np.meshgrid(i, i, indexing="ij")
    return np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2) / (2.0 * width ** 2))


def run(form, eps=1e-12, kind_p="R", d_cells=0.44, n=32, t_end=20.0, eps_f=0.0, dt_scale=1.0, offset=None,
        theta=45.0, probe=None):
    """``form`` P0g / P0xg (design/178 15.5): with cell_coefficient = "gfm" (the library's option; a control).
    ``form`` P0x / P2x: P0 / P2 with the height axis of ``position`` fixed to x (design/178 14.3: the control
    that stops the tie switching; the audit's intervention, audit/p292/axis.py). ``kind_p = "none"`` with a
    ``probe`` (cases.r0_eval_seeded.Probe): the perturbation of design/264 after start(), the probe read every step.
    ``theta``: the interface's angle (45 by default)."""
    FORCE0["a"] = None
    base, coef = form, "mean"
    if base in ("P0g", "P0xg", "P2g", "P2xg"):      # design/178 15.5: cell_coefficient = "gfm" (a control)
        base, coef = base[:-1], "gfm"
    axis = base in ("P0x", "P2x")
    base = base[:-1] if axis else base
    with (axis_fixed_x() if axis else contextlib.nullcontext()):
        if base.endswith("F") and kind_p == "I":  # the unperturbed plane's first face force, by one step of it
            _run(base, eps=0.0, kind_p="R", d_cells=d_cells, n=n, t_end=1e-3, offset=offset, theta=theta,
                 kind=coef)
            FORCE0["a"] = FORCE0["first"]
        out = _run(base, eps, kind_p, d_cells, n, t_end, eps_f, dt_scale, offset, theta, probe, kind=coef)
    out["form"], out["cell_coefficient"], out["axis_fixed_x"] = form, coef, axis
    FORCE0["a"] = None
    return out


@contextlib.contextmanager
def axis_fixed_x():
    """The height axis of ``interface.heights.position`` fixed to x (``first_x`` always true): the audit's form
    (audit/p292/axis.py), as a context. Every caller reads ``position`` from the modules at the call (the heights
    module, two_phase's import, cases.r0_178_t's local import)."""
    import importlib
    import inspect

    H = importlib.import_module("basilisk_cupy.interface.heights")
    tp = importlib.import_module("basilisk_cupy.interface.two_phase")
    orig = H.position
    src = inspect.getsource(orig)
    old = "first_x = ~(xp.abs(nx_) < xp.abs(ny_))"
    assert old in src, "position() changed: the axis control is not applicable"
    ns = {}
    exec(src.replace(old, "first_x = xp.ones_like(nx_, dtype=bool)"), H.__dict__, ns)   # noqa: S102
    H.position = tp.position = ns["position"]
    try:
        yield ns["position"]
    finally:
        H.position = tp.position = orig


def _run(form, eps=1e-12, kind_p="R", d_cells=0.44, n=32, t_end=20.0, eps_f=0.0, dt_scale=1.0, offset=None,
         theta=45.0, probe=None, kind="mean"):
    import warnings

    warnings.filterwarnings("ignore")
    import importlib

    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.heights import NODATA
    from basilisk_cupy.time import basilisk_centered as bcm
    from cases.r0_178_e2 import plane_fraction
    from cases.r0_178_t import potentials
    from cases.r0p2_pressure_momentum import hydrostatic
    from cases.r0t_v0_record import recorded, usable

    fractions = importlib.import_module("basilisk_cupy.interface.fractions")
    off = 0.0137 * 32 / n if abs(d_cells - 0.44) < 1e-12 else d_cells / n     # 0.44 cells at every N
    if offset is not None:                       # design/178 13.6: the offset fixed as a LENGTH (d_cells unused)
        off = float(offset)
    rng = np.random.default_rng(0)
    rv = [rng.uniform(-1.0, 1.0, (n, n)) for _ in range(2)]
    rf = np.random.default_rng(1).uniform(-1.0, 1.0, (n, n))

    def frac(grid, phi, **k):
        f = plane_fraction(grid, theta, off)
        if kind_p == "I":
            mixed = (f >= 1e-6) & (f <= 1 - 1e-6)
            df = np.where(mixed, eps_f * rf, 0.0)
            df[mixed] -= df[mixed].mean()
            f = f + df
        return grid.xp.asarray(f)

    record = {}
    steps = {"u": [], "t": []}
    sets = []
    where = []                                            # #178 (F, after #291): where the growth is, every 0.1
    from cases.r0_178_corner_count import wall_points

    wall_cells = [(x * n - 0.5, y * n - 0.5) for x, y in wall_points(theta, off)]  # in cell-index units
    orig_start, orig_step = bcm.CenteredNS.start, bcm.CenteredNS.step
    state = {"phi_cells0": None, "next": 0.1, "tp": None}

    def start(self, *a, **k):
        self.DT = self.DT * dt_scale                    # design 12.7: DT = 0.5 / N (x 1/2, 1/4)
        if kind_p in ("R", "L-corner", "L-centre"):
            if kind_p == "R":
                add = [eps * r for r in rv]
            else:
                f = to_numpy(state["tp"].f.interior)
                mixed = np.argwhere((f > 0) & (f < 1))
                target = np.array([0.0, n - 1.0]) if kind_p == "L-corner" else np.array([n / 2 - 0.5, n / 2 - 0.5])
                c = tuple(int(v) for v in mixed[np.argmin(((mixed - target) ** 2).sum(axis=1))])
                g = _gauss(n, c)
                add = [eps * g, eps * g]
                record["L_centre_cell"] = [int(c[0]), int(c[1])]
            for comp, v in zip(self.u.components, add):
                comp.interior = comp.interior + self.grid.xp.asarray(v)
        r = orig_start(self, *a, **k)
        if probe is not None:                           # design/264: the perturbation after start()
            probe.start(self)
        return r

    def step(self, *a, **k):
        r = orig_step(self, *a, **k)
        if probe is not None:
            probe.step(self)
        u = [to_numpy(c.interior) for c in self.u.components]
        sp = np.sqrt(u[0] ** 2 + u[1] ** 2)
        steps["u"].append(float(sp.max()))
        steps["t"].append(float(self.clock.t))
        if len(steps["u"]) == 1:
            loc = np.unravel_index(np.argmax(sp), sp.shape)
            corner = sp[0:3, n - 3:n].max()
            mask = np.ones_like(sp, bool)
            mask[0:3, n - 3:n] = False
            mask[n - 3:n, 0:3] = False
            record["eps1"] = float(sp.max())
            record["eps1_place"] = [int(loc[0]), int(loc[1])]
            record["eps1_in_corner"] = bool((loc[0] < 3 and loc[1] >= n - 3) or (loc[0] >= n - 3 and loc[1] < 3))
            record["corner_over_interior"] = float(corner / max(sp[mask].max(), 1e-300))
        if float(self.clock.t) >= state["next"] - 1e-9:
            tp = state["tp"]
            phi = None
            for pot in tp.potentials:
                p = to_numpy(pot(tp))
                phi = p if phi is None else phi
            cells = set(map(tuple, np.argwhere(phi < NODATA / 2)))
            if state["phi_cells0"] is None:
                state["phi_cells0"] = cells
            c0 = state["phi_cells0"]
            sets.append({"t": float(self.clock.t), "n": len(cells), "in": len(cells - c0), "out": len(c0 - cells)})
            where.append(dict(where_growth(sp, to_numpy(tp.f.interior), wall_cells, corner=n / 16.0,
                                           near=n / 16.0), t=float(self.clock.t)))
            state["next"] += 0.1
        return r

    from basilisk_cupy.interface import two_phase

    orig_init = two_phase.TwoPhase.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        state["tp"] = self

    t0 = time.time()
    fractions_orig = fractions.fraction
    fractions.fraction = frac
    bcm.CenteredNS.start, bcm.CenteredNS.step = start, step
    two_phase.TwoPhase.__init__ = init
    try:
        with recorded(every_step=False) as rec, potentials(FORMS[form], record), \
                face_force_subtracted(form.endswith("F")):
            out = hydrostatic(kind, theta, "reduced", n, t_end=t_end, offset=off, samples=(t_end,))
    finally:
        fractions.fraction = fractions_orig
        bcm.CenteredNS.start, bcm.CenteredNS.step = orig_start, orig_step
        two_phase.TwoPhase.__init__ = orig_init
    t = np.array(steps["t"])
    u = np.array(steps["u"])
    K = int(round(t_end))
    m = [float(u[(t > k - 1 + 1e-12) & (t <= k + 1e-12)].max()) if ((t > k - 1) & (t <= k)).any() else None
         for k in range(1, K + 1)]
    e1 = record.get("eps1", 0.0)
    ks = [k for k in range(1, K + 1) if m[k - 1] is not None and 10 * e1 < m[k - 1] < 1e-6]
    lin = len(ks) >= 4
    if not lin:
        ks = [k for k in range(5, K + 1) if m[k - 1] is not None and m[k - 1] > 0]
    sigma = float(np.polyfit(ks, np.log([m[k - 1] for k in ks]), 1)[0]) if len(ks) >= 2 else None
    grows = sigma is not None and sigma > 0.05 and m[-1] > 3 * m[4]
    no = sigma is not None and sigma <= 0.05 and m[-1] <= 3 * m[4]
    verdict = "grows" if grows else ("does not grow" if no else "undecided")
    return {"form": form, "eps": eps, "kind_p": kind_p, "eps_f": eps_f, "d_cells": d_cells if offset is None else
            None, "offset": off, "offset_cells": off * n, "offset_fixed_length": offset is not None, "n": n,
            "dt_scale": dt_scale,
            "t_end": t_end, "failed": out.get("failed"), "envelope": m, "sigma": sigma, "sigma_range_k": ks,
            "sigma_linear_range": lin, "verdict": verdict, "eps1": e1, "eps1_place": record.get("eps1_place"),
            "eps1_in_corner": record.get("eps1_in_corner"), "corner_over_interior": record.get("corner_over_interior"),
            "phi0_max": record.get("phi0_max"), "interface_sets": sets, "where": where, "theta": theta, "corners": record.get("corners", [])[:: 10],
            "L_centre_cell": record.get("L_centre_cell"), "steps": len(u), "usable": usable(rec),
            "solves": rec["solves"], "seconds": time.time() - t0, "umax_steps": u[:: 5].tolist()}


def jobs():
    J = [dict(form=f, eps=e) for f in ("P0", "P1", "P2") for e in (1e-14, 1e-12, 1e-10)]          # 9
    J += [dict(form=f, eps=e) for f in ("P0F", "P1F") for e in (1e-12, 1e-10)]                    # 4
    J += [dict(form=f, eps=0.0, kind_p="I", eps_f=ef) for f in ("P0F", "P2") for ef in (1e-9, 1e-8)]  # 4
    J += [dict(form=f, d_cells=d) for f in ("P0", "P2") for d in (0.1, 0.75, 1.0, 2.0)]           # 8
    J += [dict(form=f, n=64) for f in ("P0", "P1", "P2")]                                         # 3
    J += [dict(form=f, kind_p=k) for f in ("P0", "P2") for k in ("L-corner", "L-centre")]         # 4
    J += [dict(form="P2", d_cells=1.0, t_end=60.0)]                                               # 1
    return J


def _job(kw):
    try:
        return run(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback

        return dict(kw, error=repr(exc)[:300], traceback=traceback.format_exc()[-2000:])


def jobs_12_7():
    """design/178 section 12.7 (fixed before the measurement): P2 at eps = 1e-13; P0 and P2 at dt / 2 and dt / 4."""
    return [dict(form="P2", eps=1e-13)] + [dict(form=f, dt_scale=s) for f in ("P0", "P2") for s in (0.5, 0.25)]


def jobs_13_6():
    """design/178 section 13.6 (fixed before the measurement): the base's physical place (offset 0.0137 as a length)
    at N = 64 (0.88 cells from the corner) and N = 128 (1.75 cells), P0 and P2. N = 32: note 138's runs."""
    return [dict(form=f, n=n, offset=0.0137) for n in (128, 64) for f in ("P0", "P2")]


def main():
    import multiprocessing as mp
    import sys

    if len(sys.argv) > 1 and sys.argv[1] in ("12.7", "13.6"):
        res = []
        which = sys.argv[1]
        path = os.path.join("docs", "figures", "r0_178_p_%s.json" % which.replace(".", "_"))
        J = jobs_12_7() if which == "12.7" else jobs_13_6()
        with mp.get_context("spawn").Pool(len(J)) as pool:
            for r in pool.imap_unordered(_job, J):
                res.append(r)
                with open(path, "w") as fh:
                    json.dump(res, fh, default=float)
                print({k: r.get(k) for k in ("form", "eps", "n", "offset_cells", "dt_scale", "verdict", "sigma",
                                              "sigma_linear_range",
                                              "eps1", "steps", "usable", "error")}, flush=True)
        return
    J = sorted(jobs(), key=lambda k: -(k.get("n", 32) ** 2 * k.get("t_end", 20.0)))
    res = []
    path = os.path.join("docs", "figures", "r0_178_p.json")
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "8"))) as pool:
        for r in pool.imap_unordered(_job, J):
            res.append(r)
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)
            print({k: r.get(k) for k in ("form", "eps", "kind_p", "eps_f", "d_cells", "n", "t_end", "verdict", "sigma",
                                          "eps1", "eps1_in_corner", "usable", "error")}, flush=True)


if __name__ == "__main__":
    main()
