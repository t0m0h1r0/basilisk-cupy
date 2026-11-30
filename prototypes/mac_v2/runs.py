"""#319 V-2 (design/319 12.3): the single runs of the two-phase prototype.

  w4        R10's Poiseuille (design/198 8.4's G1): x periodic, no-slip walls, rho (1, 1/ratio), mu (1, 1/visc), the
            common pressure gradient F = 1 (the face acceleration F / rho_F), the interface on y = 1/2 + offset h, at
            rest; the seed s (1 + cos 2 pi 8 x) added to the fraction of the interface's row (design/198 7's P3). Per
            step: the x-uniformity max(|u - <u>_x|, |v|), the change of f, the interface face's u_y mode-8 amplitude
            and its one-step factor, dt.
  layers    W3: R10's Couette / Poiseuille against the exact unsteady solution (face averages split at the interface).
"""

from __future__ import annotations

import math
import time

import numpy as np

from prototypes.mac_v2.s1 import S1TwoPhase
from prototypes.mac_v2.tp import TwoPhaseGrid

M_MODE = 8


def _nsteps(t_end, dt):
    """design/319 12 (PR #363): n = ceil(t_end / dt), dt fixed (the last step not shortened); a ratio within 1e-9
    (relative) of an integer is that integer (C's note)."""
    x = t_end / dt
    k = round(x)
    return int(k) if abs(x - k) <= 1e-9 * max(1.0, abs(x)) else int(math.ceil(x))


def layer_fraction(n, yi):
    h = 1.0 / n
    return np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))


def w4(n=32, ratio=1000.0, visc=55.0, offset=0.0, dtn=0.098, t_end=8.0, seed=0.0, explicit_force=False, tol=1e-10,
       shear="harmonic_line", record_every=1, kind="poiseuille", seed_kind="fraction"):
    h = 1.0 / n
    rho, mu = (1.0, 1.0 / ratio), (1.0, 1.0 / visc)
    g = TwoPhaseGrid(n, "walls", rho=rho, mu=mu, shear=shear,
                     wall_u=(-0.5, 0.5) if kind == "couette" else (0.0, 0.0))   # 12.6 Q2 (a): Couette, no force
    yi = 0.5 + offset * h
    f0 = layer_fraction(n, yi)
    j0 = min(int(yi / h), n - 1)
    xc = (np.arange(n) + 0.5) * h
    f = f0.copy()
    if seed_kind == "fraction":
        f[:, j0] += seed * (1.0 + np.cos(2 * math.pi * M_MODE * xc))
    force = (lambda t: (np.ones((n, n)), np.zeros((n, n + 1)))) if kind == "poiseuille" else None   # noqa: E731
    I = S1TwoPhase(g, force=force, tol=tol, uref=1.0, explicit_force=explicit_force)
    u, v = g.zeros()
    xu0 = 0.0
    if seed_kind == "velocity" and seed:                       # design/319 12.6 Q2 (b) (PR #365): the velocity seed
        jy = min(max(int(round(yi / h)), 1), n - 1)            # the y face at the interface position
        v[:, jy] += seed * np.cos(2 * math.pi * 1 * xc)          # m = 1, the long wave (PR #365, second edition)
        u, v, _ = g.project(u, v, f, 1e-13 / h)                 # the initial projection: D q = 0
    xu0 = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))   # t = 0: recorded, not used in m_k
    dt = dtn / n
    steps = _nsteps(t_end, dt)                  # design/319 12 (PR #363): ceil, dt fixed
    jf = min(j0 + 1, n - 1)
    series, blew, prev = [], None, None
    div_max, div_max8 = 0.0, 0.0
    t0 = time.time()
    try:
        for s in range(steps):
            f, u, v = I.step(f, u, v, s * dt, dt)
            t = (s + 1) * dt
            xu = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))
            fch = float(np.abs(f - f0).max())
            amp = float(abs(np.fft.rfft(v[:, jf])[M_MODE])) * 2 / n
            dv = g.h * float(np.abs(g.div(u, v)).max())          # A (12.3): every step (PR #364 C's important 1)
            div_max = max(div_max, dv)
            if t <= 8.0 * (1 + 1e-9):
                div_max8 = max(div_max8, dv)
            fac = amp / prev if prev else None
            prev = amp if amp > 0 else None
            if s % record_every == 0 or s == steps - 1:
                series.append((t, xu, fch, amp, fac))
            if not (np.isfinite(xu) and np.isfinite(fch)) or xu > 1.0:
                blew = "stopped at t = %.4f, x-uniformity %.3e" % (t, xu)
                break
    except RuntimeError as exc:
        blew = "solver: " + repr(exc)[:150]
    st = g.stats
    return {"kind": kind, "seed_kind": seed_kind, "x_uniformity_t0": xu0, "n": n, "ratio": ratio, "visc": visc, "offset": offset, "dtn": dtn, "dt": dt, "t_end": t_end, "seed": seed,
            "explicit_force": explicit_force, "div_max": div_max, "div_max_t8": div_max8, "Pi": (1.0 / rho[1]) * dt * dt / h, "steps": len(series), "blew": blew,
            "series": series, "seconds": time.time() - t0,
            "stage_outer_max": max(st["stage_outer"]) if st["stage_outer"] else 0,
            "stage_outer_mean": float(np.mean(st["stage_outer"])) if st["stage_outer"] else 0.0,
            "stage_inner_mean": float(np.mean(st["stage_inner"])) if st["stage_inner"] else 0.0,
            "poisson_iterations": st["poisson_iterations"], "poisson_calls": st["poisson_calls"],
            "poisson_seconds": st["poisson_seconds"], "inner_seconds": st["inner_seconds"], "steps_planned": steps,
            "margin_min": min((r["margin_min"] for r in I.T.records), default=None),
            "W_min": min((r.get("W_min", np.inf) for r in I.T.records), default=None)}


def series_of(rec):
    """(t, x-uniformity, fraction change) arrays of a w4 record (for the (vii) reading)."""
    s = rec["series"]
    return (np.array([x[0] for x in s]), np.array([x[1] for x in s]), np.array([x[2] for x in s]))
